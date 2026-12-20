use super::*;
use nuvec_nn::{self as nn, MaxPool2d};
use safetensors::{Dtype, SafeTensors};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

pub fn verify(bytes: &[u8], pose: bool) -> Result<()> {
    let expected = if pose {
        "08c76047b41744c027c8150e81d1dbbd94f996656cf5be266491367ae7fad072"
    } else {
        "5788ff529e26961281ebeb26facecaea38ec9a79a3ad2282995ab899eb905626"
    };
    if bytes.len() > 8388608
        || Sha256::digest(bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
            != expected
    {
        return Err(Invalid("weights", "wrong task or damaged nano checkpoint").into());
    }
    Ok(())
}
struct Layer {
    w: Array,
    b: Array,
    activate: bool,
}
pub struct Net {
    layers: HashMap<String, Layer>,
    pose: bool,
}
impl Net {
    pub fn load(bytes: &[u8], pose: bool) -> Result<Self> {
        // The digest pins every key, shape and dtype, including unused training counters.
        let st = SafeTensors::deserialize(bytes)?;
        let get = |key: &str| -> Result<Vec<f32>> {
            let t = st.tensor(key)?;
            Ok(match t.dtype() {
                Dtype::F16 => t
                    .data()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| half::f16::from_le_bytes([p[0], p[1]]).to_f32())
                    .collect(),
                Dtype::F32 => t
                    .data()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| f32::from_le_bytes(*p))
                    .collect(),
                _ => return Err("expected floating weights".into()),
            })
        };
        let mut layers = HashMap::new();
        for name in st.names() {
            let t = st.tensor(name)?;
            let [o, c, k, _] = *t.shape() else { continue };
            if name == "head.dfl.conv.weight" {
                if get(name)? != (0..16).map(|i| i as f32).collect::<Vec<_>>() {
                    return Err("invalid distance bins".into());
                }
                continue;
            }
            let normalized = name.ends_with(".conv.weight");
            let base = name
                .strip_suffix(if normalized {
                    ".conv.weight"
                } else {
                    ".weight"
                })
                .ok_or("kernel key")?;
            let raw = get(name)?;
            let (scale, bias) = if normalized {
                let bn = |field| get(&format!("{base}.bn.{field}"));
                let scale: Vec<_> = bn("weight")?
                    .iter()
                    .zip(bn("running_var")?)
                    .map(|(g, v)| g / (v + 0.001).sqrt())
                    .collect();
                let bias = bn("bias")?
                    .iter()
                    .zip(bn("running_mean")?)
                    .zip(&scale)
                    .map(|((b, m), s)| b - m * s)
                    .collect::<Vec<_>>();
                (scale, bias)
            } else {
                (vec![1.; o], get(&format!("{base}.bias"))?)
            };
            let mut w = Vec::with_capacity(raw.len());
            for (i, s) in scale.iter().enumerate() {
                for j in 0..k * k {
                    for ch in 0..c {
                        w.push(raw[(i * c + ch) * k * k + j] * s)
                    }
                }
            }
            layers.insert(
                base.to_owned(),
                Layer {
                    w: Array::from(w).reshape([o, k, k, c]),
                    b: Array::from(bias),
                    activate: normalized,
                },
            );
        }
        Ok(Self { layers, pose })
    }
    fn conv(&self, x: &Array, name: &str, stride: i32) -> Array {
        let l = &self.layers[name];
        let y = ops::conv2d(x, &l.w, stride, l.w.shape()[1] / 2, 1, 1) + l.b.clone();
        if l.activate { nn::silu(&y) } else { y }
    }
    fn block(&self, x: &Array, name: &str, n: usize, skip: bool) -> Array {
        let mut parts = ops::split(&self.conv(x, &format!("{name}.cv1"), 1), 2, 3);
        for i in 0..n {
            let x = parts.last().unwrap();
            let key = format!("{name}.bottleneck.{i}");
            let a = self.conv(x, &format!("{key}.cv1"), 1);
            let b = self.conv(&a, &format!("{key}.cv2"), 1);
            parts.push(if skip { b + x.clone() } else { b });
        }
        self.conv(&ops::concatenate(&parts, 3), &format!("{name}.cv2"), 1)
    }
    pub fn forward(&self, input: &Array) -> Result<Vec<f32>> {
        let down = |x: &Array, name: &str| self.conv(x, name, 2);
        let up = |x: &Array| ops::repeat(&ops::repeat(x, 2, 1), 2, 2);
        let cat = |a, b| ops::concatenate(&[a, b], 3);
        let x = down(&down(input, "net.b1.0"), "net.b1.1");
        let x = self.block(&x, "net.b2.0", 1, true);
        let a = self.block(&down(&x, "net.b2.1"), "net.b2.2", 2, true);
        let b = self.block(&down(&a, "net.b3.0"), "net.b3.1", 2, true);
        let c = self.block(&down(&b, "net.b4.0"), "net.b4.1", 1, true);
        let mut pools = vec![self.conv(&c, "net.b5.0.cv1", 1)];
        for _ in 0..3 {
            let p = ops::pad(
                pools.last().unwrap(),
                &[(0, 0), (2, 2), (2, 2), (0, 0)],
                ops::PadMode::Constant,
                0.,
            );
            pools.push(MaxPool2d::new(5).stride(1).forward(&p));
        }
        let c = self.conv(&ops::concatenate(&pools, 3), "net.b5.0.cv2", 1);
        let mid = self.block(&cat(up(&c), b), "fpn.n1", 1, false);
        let small = self.block(&cat(up(&mid), a), "fpn.n2", 1, false);
        let medium = self.block(&cat(down(&small, "fpn.n3"), mid), "fpn.n4", 1, false);
        let large = self.block(&cat(down(&medium, "fpn.n5"), c), "fpn.n6", 1, false);
        let mut heads = vec![];
        for (i, x) in [small, medium, large].iter().enumerate() {
            let mut parts = vec![];
            for cv in 2..=if self.pose { 4 } else { 3 } {
                let mut y = x.clone();
                for j in 0..3 {
                    y = self.conv(&y, &format!("head.cv{cv}.{i}.{j}"), 1);
                }
                parts.push(y);
            }
            let y = ops::concatenate(&parts, 3);
            heads.push(y.reshape([-1, y.shape()[3]]));
        }
        Ok(ops::concatenate(&heads, 0).to_vec::<f32>()?)
    }
}
