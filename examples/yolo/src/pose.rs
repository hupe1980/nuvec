pub fn joints(row: &mut [f32], x: f32, y: f32, s: f32) {
    for p in row.as_chunks_mut::<3>().0 {
        p[0] = (2. * p[0] + x) * s;
        p[1] = (2. * p[1] + y) * s;
        p[2] = super::sigmoid(p[2]);
    }
}
