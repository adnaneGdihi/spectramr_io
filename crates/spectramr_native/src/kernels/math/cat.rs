//! `torch.cat(parts, dim=0)`'s shape rule and byte concatenation, with torch's error texts: the
//! ranks agree, every size but the first agrees, a part has at least one axis. The dtype promotion
//! is the caller's (`sample::concat`); here every part already holds one dtype.

use super::super::super::core::error::{Error, Result};
use super::stack::concat_rows;

/// The shape of `parts` concatenated on axis 0, or torch's error.
pub fn cat_shape(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    let first = shapes.first().ok_or_else(|| {
        Error::Runtime("torch.cat(): expected a non-empty list of Tensors".into())
    })?;
    for (k, s) in shapes.iter().enumerate().skip(1) {
        if s.len() != first.len() {
            return Err(Error::Runtime(format!(
                "Tensors must have same number of dimensions: got {} and {}",
                first.len(),
                s.len()
            )));
        }
        if let Some(d) = (1..s.len()).find(|&d| s[d] != first[d]) {
            return Err(Error::Runtime(format!(
                "Sizes of tensors must match except in dimension 0. Expected size {} but got \
                 size {} for tensor number {k} in the list.",
                first[d], s[d]
            )));
        }
    }
    if first.is_empty() {
        return Err(Error::Runtime(
            "zero-dimensional tensor (at position 0) cannot be concatenated".into(),
        ));
    }
    let mut out = first.to_vec();
    out[0] = shapes.iter().map(|s| s[0]).sum();
    Ok(out)
}

/// The bytes of `parts` (row-major, one dtype) concatenated on axis 0 into `dst`.
pub fn cat_bytes(parts: &[&[u8]], dst: &mut [u8]) -> Result<()> {
    concat_rows(parts, 1, dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn torch_refusals_and_the_shape() {
        assert_eq!(cat_shape(&[&[2, 3], &[4, 3]]).unwrap(), [6, 3]);
        let rank = cat_shape(&[&[2, 3], &[2]]).unwrap_err().to_string();
        assert_eq!(
            rank,
            "Tensors must have same number of dimensions: got 2 and 1"
        );
        let size = cat_shape(&[&[2, 3], &[2, 4]]).unwrap_err().to_string();
        assert!(
            size.contains("Expected size 3 but got size 4 for tensor number 1"),
            "{size}"
        );
        assert!(cat_shape(&[&[], &[]]).is_err());
        let mut dst = [0u8; 4];
        cat_bytes(&[&[1, 2], &[3, 4]], &mut dst).unwrap();
        assert_eq!(dst, [1, 2, 3, 4]);
    }
}
