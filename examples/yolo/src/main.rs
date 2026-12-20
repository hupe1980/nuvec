use model::Net;
#[cfg(test)]
use model::verify;
use nuvec::{Array, Device, ops, with_stream};
use std::{fs, io::Read, time::Instant};
mod model;
mod pose;
#[cfg(test)]
mod tests;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[derive(Debug)]
struct Invalid(&'static str, &'static str);
impl std::fmt::Display for Invalid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.0, self.1)
    }
}
impl std::error::Error for Invalid {}
fn dims(w: usize, h: usize) -> Result<(usize, usize)> {
    if w == 0 || h == 0 || w.saturating_mul(h) > 16_000_000 {
        return Err(Invalid("dimensions", "invalid image dimensions").into());
    }
    let axis = |v: usize| v * 640 / w.max(h) / 32 * 32;
    if axis(w) == 0 || axis(h) == 0 {
        return Err(Invalid("dimensions", "extreme aspect ratio").into());
    }
    Ok((axis(w), axis(h)))
}
fn threshold(field: &'static str, t: f32) -> Result<f32> {
    if !(0.0..=1.0).contains(&t) {
        return Err(Invalid(field, "expected a finite number in [0,1]").into());
    }
    Ok(t)
}
fn pixels(rgb: Vec<u8>, w: usize, h: usize) -> Result<image::RgbImage> {
    dims(w, h)?;
    if rgb.len() != w * h * 3 {
        return Err(Invalid("rgb", "invalid RGB length").into());
    }
    Ok(image::RgbImage::from_raw(w as _, h as _, rgb).unwrap())
}
fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}
fn decode(raw: &[f32], pose: bool, w: usize, h: usize) -> Vec<f32> {
    let size = if pose { 116 } else { 144 };
    let mut rows = raw.chunks_exact(size);
    let mut out = Vec::with_capacity(raw.len() / size * (size - 60));
    for stride in [8, 16, 32] {
        let s = stride as f32;
        for y in 0..h / stride {
            for x in 0..w / stride {
                let row = rows.next().unwrap();
                let mut d = [0.; 4];
                for (j, v) in row[..64].as_chunks::<16>().0.iter().enumerate() {
                    let m = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0.;
                    for (i, b) in v.iter().enumerate() {
                        let t = (b - m).exp();
                        d[j] += i as f32 * t;
                        z += t;
                    }
                    d[j] /= z;
                }
                let (x, y) = (x as f32, y as f32);
                out.extend([
                    (x + 0.5 + (d[2] - d[0]) * 0.5) * s,
                    (y + 0.5 + (d[3] - d[1]) * 0.5) * s,
                    (d[2] + d[0]) * s,
                    (d[3] + d[1]) * s,
                ]);
                if pose {
                    out.push(sigmoid(row[64]));
                    let i = out.len();
                    out.extend_from_slice(&row[65..]);
                    pose::joints(&mut out[i..], x, y, s);
                } else {
                    out.extend(row[64..].iter().copied().map(sigmoid));
                }
            }
        }
    }
    out
}
#[derive(serde::Serialize)]
struct Hit {
    class: usize,
    score: f32,
    #[serde(rename = "box")]
    b: [f32; 4],
    points: Vec<[f32; 3]>,
}
fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let area = |[x, y, r, d]: [f32; 4]| (r - x + 1.).max(0.) * (d - y + 1.).max(0.);
    let i = area([
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]);
    i / (area(a) + area(b) - i)
}
fn report(
    data: &[f32],
    pose: bool,
    (w, h): (usize, usize),
    (rw, rh): (usize, usize),
    conf: f32,
    nms: f32,
) -> Vec<Hit> {
    let mut hits = vec![];
    let sx = |v: f32| (v * (w as f32 / rw as f32)).clamp(0., (w - 1) as f32);
    let sy = |v: f32| (v * (h as f32 / rh as f32)).clamp(0., (h - 1) as f32);
    for r in data.chunks_exact(if pose { 56 } else { 84 }) {
        let mut class = 0;
        if !pose {
            for i in 1..80 {
                if r[4 + i] > r[4 + class] {
                    class = i
                }
            }
        }
        let score = r[4 + class];
        if score <= conf {
            continue;
        }
        let (a, b) = (r[2] * 0.5, r[3] * 0.5);
        let points = if pose {
            r[5..]
                .as_chunks::<3>()
                .0
                .iter()
                .map(|p| [sx(p[0]), sy(p[1]), p[2]])
                .collect()
        } else {
            vec![]
        };
        hits.push(Hit {
            class,
            score,
            b: [r[0] - a, r[1] - b, r[0] + a, r[1] + b],
            points,
        });
    }
    hits.sort_by(|a, b| a.class.cmp(&b.class).then(b.score.total_cmp(&a.score)));
    let mut keep: Vec<Hit> = vec![];
    for hit in hits {
        if !keep
            .iter()
            .rev()
            .take_while(|a| a.class == hit.class)
            .any(|a| iou(a.b, hit.b) > nms)
        {
            keep.push(hit)
        }
    }
    for hit in &mut keep {
        let [x, y, r, b] = hit.b;
        hit.b = [sx(x), sy(y), sx(r), sy(b)];
    }
    keep
}
fn read(path: &str, limit: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    fs::File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut buf)?;
    Ok(buf)
}
fn decode_image(bytes: &[u8]) -> Result<image::RgbImage> {
    if bytes.len() > 48_000_000 {
        return Err(Invalid("image", "file exceeds 48 MB").into());
    }
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_alloc = Some(192_000_000);
    reader.limits(limits);
    let decoder = reader.into_decoder()?;
    let (w, h) = image::ImageDecoder::dimensions(&decoder);
    dims(w as usize, h as usize)?;
    Ok(image::DynamicImage::from_decoder(decoder)?.into_rgb8())
}

fn main() -> Result<()> {
    let a: Vec<_> = std::env::args().collect();
    if !matches!(a.len(), 5 | 7 | 9) {
        return Err("usage: nuvec-yolo cpu|metal detect|pose weights.safetensors photo.jpg|photo.png or image.rgb width height [confidence iou]".into());
    }
    let pose = match a[2].as_str() {
        "detect" => false,
        "pose" => true,
        _ => return Err(Invalid("task", "unknown task").into()),
    };
    if !matches!(a[1].as_str(), "cpu" | "metal") {
        return Err(Invalid("device", "use cpu or metal").into());
    }
    let conf = threshold("confidence", a.get(7).map_or(Ok(0.25), |s| s.parse())?)?;
    let nms = threshold("iou", a.get(8).map_or(Ok(0.45), |s| s.parse())?)?;
    let im = if a.len() == 5 {
        decode_image(&read(&a[4], 48_000_000)?)?
    } else {
        let (w, h) = (a[5].parse()?, a[6].parse()?);
        dims(w, h)?;
        pixels(read(&a[4], w * h * 3)?, w, h)?
    };
    let (w, h) = (im.width() as usize, im.height() as usize);
    let (rw, rh) = dims(w, h)?;
    let weights = read(&a[3], 8388608)?;

    let start = Instant::now();
    model::verify(&weights, pose)?;
    with_stream(Device::from_backend(&a[1])?, || -> Result<()> {
        let net = Net::load(&weights, pose)?;
        eprintln!("load {:?}", start.elapsed());
        let start = Instant::now();
        let rgb = image::imageops::resize(
            &im,
            rw as _,
            rh as _,
            image::imageops::FilterType::CatmullRom,
        );
        let x = Array::from(
            rgb.into_raw()
                .into_iter()
                .map(|b| b as f32 * (1. / 255.))
                .collect::<Vec<_>>(),
        )
        .reshape([1, rh, rw, 3]);
        let raw = net.forward(&x)?;
        let data = decode(&raw, pose, rw, rh);
        if !data.iter().all(|v| v.is_finite()) {
            return Err("nonfinite prediction".into());
        }
        let hits = report(&data, pose, (w, h), (rw, rh), conf, nms);
        eprintln!("inference {:?}", start.elapsed());
        println!("{}", serde_json::to_string(&hits)?);
        Ok(())
    })
}
