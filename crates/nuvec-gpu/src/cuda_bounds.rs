//! Host checks for CUDA's signed 32-bit element addressing. Testable without a driver.

/// Check an entire nonempty view, including negative strides, before computing a pointer.
pub(crate) fn fits(
    capacity: usize,
    offset: usize,
    count: usize,
    layout: Option<(&[usize], &[i32])>,
) -> bool {
    if count == 0 {
        return true;
    }
    if offset >= capacity || count - 1 > i32::MAX as usize {
        return false;
    }
    let Some((shape, strides)) = layout else {
        return count <= capacity - offset;
    };
    // PTX multiplies and accumulates signed deltas relative to the offset pointer.
    let (mut low, mut high) = (0_i64, 0_i64);
    for (&dim, &stride) in shape.iter().zip(strides) {
        // Every dimension of a nonempty, checked product is at most count.
        let delta = (dim as i64 - 1) * i64::from(stride);
        low += delta.min(0);
        high += delta.max(0);
        if low < i64::from(i32::MIN) || high > i64::from(i32::MAX) {
            return false;
        }
    }
    (-low) as usize <= offset && (high as usize) < capacity - offset
}

pub(crate) fn elements(shape: &[usize]) -> Option<usize> {
    if shape.contains(&0) {
        return Some(0);
    }
    shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
}

/// Convert element units to a checked byte range within the logical buffer.
pub(crate) fn readback(
    len: usize,
    offset: usize,
    count: usize,
    width: usize,
) -> Option<(usize, usize)> {
    let capacity = len.checked_div(width)?;
    if count > capacity.checked_sub(offset)? {
        return None;
    }
    Some((offset * width, count * width))
}

/// Last exclusive index of a non-overlapping set of rows, relative to its base.
pub(crate) fn pitched_span(count: usize, width: usize, pitch: usize) -> Option<usize> {
    if count == 0 || width == 0 || pitch < width || !count.is_multiple_of(width) {
        return None;
    }
    (count / width - 1).checked_mul(pitch)?.checked_add(width)
}

/// Checked element counts in launch order: result, input, codes, scales, biases.
pub(crate) fn affine4_counts([m, n, k]: [usize; 3]) -> Option<[usize; 5]> {
    if m == 0 || n == 0 || k == 0 || !k.is_multiple_of(64) {
        return None;
    }
    let groups = n.checked_mul(k / 64)?;
    let counts = [
        m.checked_mul(n)?,
        m.checked_mul(k)?,
        n.checked_mul(k / 8)?,
        groups,
        groups,
    ];
    counts
        .iter()
        .all(|&v| v <= i32::MAX as usize)
        .then_some(counts)
}

#[test]
fn packed_extents() {
    assert_eq!(affine4_counts([3, 5, 320]), Some([15, 960, 200, 25, 25]));
    for bad in [
        [0, 1, 64],
        [1, 0, 64],
        [1, 1, 0],
        [1, 1, 63],
        [1, 1, 96],
        [usize::MAX, 2, 64],
        [1, usize::MAX, 64],
        [1, 1, 1 << 31],
        [1, 1 << 28, 64],
    ] {
        assert_eq!(affine4_counts(bad), None);
    }
    assert!(fits(201, 1, 200, None));
    assert!(!fits(200, 1, 200, None));
    assert!(!fits(200, usize::MAX, 1, None));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_and_signed_strides() {
        let layout = Some((&[2, 3][..], &[3, -1][..]));
        assert!(fits(6, 2, 6, layout));
        assert!(!fits(6, 1, 6, layout));
        assert!(!fits(5, 2, 6, layout));
        assert!(fits(1, 0, 6, Some((&[2, 3], &[0, 0]))));
        assert!(!fits(1, usize::MAX, 1, None));
        assert!(!fits(3, 1, 3, None));
    }

    #[test]
    fn pitched_rows() {
        assert_eq!(pitched_span(4 * 768, 768, 53 * 768), Some(160 * 768));
        assert_eq!(pitched_span(0, 0, 0), None);
        assert_eq!(pitched_span(4, 0, 8), None);
        assert_eq!(pitched_span(4, 2, 1), None);
        assert_eq!(pitched_span(5, 2, 3), None);
        assert_eq!(pitched_span(2, 1, usize::MAX), None);
    }

    #[test]
    fn readback_extent() {
        assert_eq!(readback(12, 1, 2, 4), Some((4, 8)));
        assert_eq!(readback(12, 3, 0, 4), Some((12, 0)));
        assert_eq!(readback(11, 1, 2, 4), None);
        assert_eq!(readback(12, 4, 0, 4), None);
        assert_eq!(readback(12, usize::MAX, 1, 4), None);
        assert_eq!(readback(12, 1, usize::MAX, 4), None);
        assert_eq!(readback(12, 0, 1, 0), None);
    }

    #[test]
    fn indexing_limits() {
        assert_eq!(elements(&[usize::MAX, 2]), None);
        assert_eq!(elements(&[usize::MAX, 2, 0]), Some(0));
        assert_eq!(elements(&[]), Some(1));
        assert!(!fits(usize::MAX, 0, 3, Some((&[3], &[i32::MAX]))));
        assert!(!fits(usize::MAX, 0, usize::MAX, None));
        assert!(fits(0, 0, 0, None));
    }
}
