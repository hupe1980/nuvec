use super::*;
#[test]
fn bounds() {
    for (w, h) in [(0, 1), (usize::MAX, 2), (4001, 4000), (1, 21), (100, 1)] {
        assert!(dims(w, h).is_err());
    }
    assert_eq!(dims(1280, 720).unwrap(), (640, 352));
    assert!(pixels(vec![0; 2], 1, 1).is_err());
    for x in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        assert!(threshold("confidence", x).is_err());
    }
}
#[test]
fn task_identity() {
    for pose in [false, true] {
        assert!(verify(&[0; 12], pose).is_err());
    }
    assert!(verify(&vec![0; 8388609], false).is_err());
}
#[test]
fn decisions() {
    let mut row = vec![0.; 84];
    row[..6].copy_from_slice(&[5., 5., 4., 4., 0.25, 0.25]);
    assert!(report(&row, false, (10, 10), (10, 10), 0.25, 0.45).is_empty());
    row[4] = 0.5;
    row[5] = 0.5;
    let mut both = row.repeat(2);
    assert_eq!(
        report(&both, false, (10, 10), (10, 10), 0.25, 0.45).len(),
        1
    );
    assert_eq!(report(&both, false, (10, 10), (10, 10), 0.25, 1.).len(), 2);
    both[89] = 0.6;
    assert_eq!(
        report(&both, false, (10, 10), (10, 10), 0.25, 0.45).len(),
        2
    );
}
#[test]
fn occluded() {
    let mut row = vec![0.; 56];
    row[4] = 0.8;
    row[5] = 4.;
    row[6] = 3.;
    let v = report(&row, true, (20, 30), (10, 10), 0.25, 0.45);
    assert_eq!(v[0].points.len(), 17);
    assert_eq!(v[0].points[0], [8., 9., 0.]);
}

#[test]
fn png_round_trip() {
    let rgb = image::RgbImage::from_pixel(32, 16, image::Rgb([17, 29, 53]));
    let mut bytes = std::io::Cursor::new(Vec::new());
    rgb.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
    assert_eq!(decode_image(bytes.get_ref()).unwrap(), rgb);
    assert!(decode_image(&bytes.get_ref()[..20]).is_err());
}
