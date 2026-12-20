//! Emit little-endian fixture parameters, inputs and all 65 causal output rows.
//! The native reference uses Nuvec operators and no browser plan.
use nuvec::{Array, Device, Quantized, fast, with_stream};
use std::io::Write;

fn main() {
    with_stream(Device::cpu(), || {
        let mut bytes = Vec::new();
        let mut seed = 0x5eeda11u32;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let norm = |size: usize| {
            let v: Vec<_> = (0..size).map(|i| 0.9 + (i % 17) as f32 * 0.01).collect();
            Array::from_slice(&v, [size as i32])
        };
        let hidden = norm(1024);
        let head = norm(128);
        let mut save_norm =
            |a: &Array| bytes.extend_from_slice(bytemuck::cast_slice(&a.to_vec::<f32>().unwrap()));
        save_norm(&hidden);
        let mut project = |x: &Array, k: i32, n: i32, bytes: &mut Vec<u8>| {
            let groups = (n * k / 64) as usize;
            let w: Vec<_> = (0..8 * groups).map(|_| random()).collect();
            let s: Vec<_> = (0..groups)
                .map(|_| 0.002 + (random() % 128) as f32 * 0.00001)
                .collect();
            let b: Vec<_> = s.iter().map(|scale| -7.5 * scale).collect();
            bytes.extend_from_slice(bytemuck::cast_slice(&w));
            bytes.extend_from_slice(bytemuck::cast_slice(&s));
            bytes.extend_from_slice(bytemuck::cast_slice(&b));
            x.quantized_matmul(
                &Quantized::affine(
                    Array::from_slice(&w, [n, k / 8]),
                    Array::from_slice(&s, [n, k / 64]),
                    Array::from_slice(&b, [n, k / 64]),
                    64,
                    4,
                ),
                true,
            )
        };
        let inputs: Vec<_> = (0..65 * 1024)
            .map(|i| ((i * 73 + i / 17) % 997) as f32 / 500. - 1.)
            .collect();
        let x = Array::from_slice(&inputs, [65, 1024]);
        let h = fast::rms_norm(&x, &hidden, 1e-6);
        let split = |a: Array, n| a.reshape([1, 65, n, 128]).transpose([0, 2, 1, 3]);
        let rotate = |a: Array| {
            fast::rope(
                &fast::rms_norm(&a, &head, 1e-6),
                128,
                false,
                Some(1e6),
                1.,
                &Array::from(0i32),
                None,
            )
        };
        let q = rotate(split(project(&h, 1024, 2048, &mut bytes), 16));
        let k = rotate(split(project(&h, 1024, 1024, &mut bytes), 8));
        let v = split(project(&h, 1024, 1024, &mut bytes), 8);
        for _ in 0..2 {
            bytes.extend_from_slice(bytemuck::cast_slice(&head.to_vec::<f32>().unwrap()));
        }
        let a = fast::scaled_dot_product_attention(
            &q,
            &k,
            &v,
            128f32.sqrt().recip(),
            &fast::AttentionOptions::causal(),
        )
        .transpose([0, 2, 1, 3])
        .reshape([65, 2048]);
        let r = project(&a, 2048, 1024, &mut bytes).add(&x);
        bytes.extend_from_slice(bytemuck::cast_slice(&hidden.to_vec::<f32>().unwrap()));
        let z = fast::rms_norm(&r, &hidden, 1e-6);
        let gate = nuvec_nn::silu(&project(&z, 1024, 3072, &mut bytes));
        let up = project(&z, 1024, 3072, &mut bytes);
        let out = project(&gate.multiply(&up), 3072, 1024, &mut bytes).add(&r);
        bytes.extend_from_slice(bytemuck::cast_slice(&inputs));
        bytes.extend_from_slice(bytemuck::cast_slice(&out.to_vec::<f32>().unwrap()));
        std::io::stdout().lock().write_all(&bytes).unwrap();
    });
}
