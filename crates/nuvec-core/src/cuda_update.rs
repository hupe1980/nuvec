//! Layout shared by CUDA graph preflight and execution.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Update {
    Keep,
    Replace,
    Rows(usize, usize, usize),
}

pub(crate) fn plan(
    shape: &[usize],
    start: &[usize],
    step: &[isize],
    len: &[usize],
) -> Option<Update> {
    if [start.len(), step.len(), len.len()]
        .iter()
        .any(|&n| n != shape.len())
    {
        return None;
    }
    let mut axis = None;
    let mut size = 1usize;
    for (i, &extent) in shape.iter().enumerate() {
        if step[i] != 1 || start[i].checked_add(len[i])? > extent {
            return None;
        }
        if len[i] != extent && axis.replace(i).is_some() {
            return None;
        }
        size = size.checked_mul(extent)?;
    }
    if size > i32::MAX as usize {
        return None;
    }
    if size == 0 || len.contains(&0) {
        return Some(Update::Keep);
    }
    let Some(i) = axis else {
        return Some(Update::Replace);
    };
    // Nonempty shape and bounded output size bound each partial product.
    let inner = shape[i + 1..].iter().product::<usize>();
    Some(Update::Rows(
        start[i] * inner,
        len[i] * inner,
        shape[i] * inner,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_intervals() {
        // Every possible interval, including an empty tail and a complete write.
        for capacity in 1..=16 {
            for start in 0..=capacity {
                for n in 0..=capacity - start {
                    let p = plan(
                        &[2, 4, capacity, 128],
                        &[0, 0, start, 0],
                        &[1; 4],
                        &[2, 4, n, 128],
                    );
                    let expected = if n == 0 {
                        Update::Keep
                    } else if n == capacity {
                        Update::Replace
                    } else {
                        Update::Rows(start * 128, n * 128, capacity * 128)
                    };
                    assert_eq!(p, Some(expected));
                }
            }
        }
        assert_eq!(
            plan(&[3, 5], &[0, 2], &[1; 2], &[3, 1]),
            Some(Update::Rows(2, 1, 5))
        );
        assert_eq!(
            plan(&[3, 5], &[1, 0], &[1; 2], &[1, 5]),
            Some(Update::Rows(5, 5, 15))
        );
    }

    #[test]
    fn rejects_invalid_layout() {
        assert_eq!(plan(&[4], &[usize::MAX], &[1], &[2]), None);
        assert_eq!(plan(&[4], &[3], &[1], &[2]), None);
        assert_eq!(plan(&[4], &[0], &[2], &[2]), None);
        assert_eq!(plan(&[4], &[0], &[-1], &[1]), None);
        assert_eq!(plan(&[4], &[], &[1], &[2]), None);
        assert_eq!(plan(&[4, 4], &[0, 0], &[1; 2], &[2, 2]), None);
        for n in [i32::MAX as usize, usize::MAX] {
            assert_eq!(plan(&[2, n], &[0, 0], &[1; 2], &[2, n]), None);
        }
    }
}
