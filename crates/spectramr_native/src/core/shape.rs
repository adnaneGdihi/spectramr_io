//! Shape arithmetic for C-contiguous buffers: the checked element count and the row-major strides.

use super::error::{Error, Result};

/// The product of `shape`, or `None` when it overflows `usize`.
pub fn count(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d))
}

/// The element count of `shape`, checked, and refused when its bytes exceed `isize::MAX`.
pub fn numel(shape: &[usize], itemsize: usize) -> Result<usize> {
    let n = count(shape)
        .ok_or_else(|| Error::Value(format!("shape {shape:?} overflows the address space")))?;
    match n.checked_mul(itemsize) {
        Some(b) if b <= isize::MAX as usize => Ok(n),
        _ => Err(Error::Value(format!(
            "shape {shape:?} of {itemsize}-byte elements exceeds the address space"
        ))),
    }
}

/// Row-major element strides of `shape`; callers check the shape with [`numel`] first.
pub fn c_strides(shape: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * shape[i + 1];
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_strides_and_refusals() {
        assert_eq!(count(&[]), Some(1));
        assert_eq!(numel(&[2, 3, 4], 8).unwrap(), 24);
        assert_eq!(c_strides(&[2, 3, 4]), vec![12, 4, 1]);
        assert_eq!(c_strides(&[]), Vec::<usize>::new());
        assert!(count(&[usize::MAX, 2]).is_none());
        assert!(numel(&[usize::MAX / 2, 2], 1).is_err());
        assert!(numel(&[1 << 62], 4).is_err());
    }
}
