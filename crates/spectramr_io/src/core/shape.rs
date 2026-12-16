//! Shape arithmetic for C-contiguous buffers: the checked element count, the row-major strides,
//! permutation checks and the row-major multi-index walk shared by the kernels and the writers.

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

/// `perm` checked to be a permutation of `0..ndim`; returns the output shape.
pub fn permuted_shape(shape: &[usize], perm: &[usize]) -> Result<Vec<usize>> {
    let mut seen = vec![false; shape.len()];
    if perm.len() != shape.len() {
        return Err(Error::Value(format!(
            "perm {perm:?} for a {}-D array",
            shape.len()
        )));
    }
    for &p in perm {
        match seen.get_mut(p) {
            Some(s) if !*s => *s = true,
            _ => {
                return Err(Error::Value(format!(
                    "{perm:?} is not a permutation of 0..{}",
                    shape.len()
                )));
            }
        }
    }
    Ok(perm.iter().map(|&p| shape[p]).collect())
}

/// Python's `repr` of a shape tuple, each size printed exactly.
pub fn repr(shape: &[usize]) -> String {
    match shape {
        [] => "()".into(),
        [n] => format!("({n},)"),
        _ => {
            let parts: Vec<String> = shape.iter().map(usize::to_string).collect();
            format!("({})", parts.join(", "))
        }
    }
}

/// Row-major multi-index of `flat` within `dims`.
pub fn unravel(mut flat: usize, dims: &[usize]) -> Vec<usize> {
    let mut idx = vec![0; dims.len()];
    for a in (0..dims.len()).rev() {
        if dims[a] > 0 {
            idx[a] = flat % dims[a];
            flat /= dims[a];
        }
    }
    idx
}

/// The next row-major multi-index (wraps to zero after the last).
pub fn advance(idx: &mut [usize], dims: &[usize]) {
    for a in (0..dims.len()).rev() {
        idx[a] += 1;
        if idx[a] < dims[a] {
            return;
        }
        idx[a] = 0;
    }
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
        assert_eq!(c_strides(&[5]), vec![1]);
        // Zero-dim strides are 0 here by design: offset arithmetic sits behind a numel check.
        assert_eq!(c_strides(&[2, 0, 3]), vec![0, 3, 1]);
        assert!(count(&[usize::MAX, 2]).is_none());
        assert!(numel(&[usize::MAX / 2, 2], 1).is_err());
        assert!(numel(&[1 << 62], 4).is_err());
        assert_eq!(repr(&[]), "()");
        assert_eq!(repr(&[3]), "(3,)");
        assert_eq!(repr(&[usize::MAX, 0]), format!("({}, 0)", usize::MAX));
    }
}
