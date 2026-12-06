//! `GraphCollateStrategy`'s flat arrays (owner ruling: Rust concatenates and offsets, Python
//! builds the PyTorch Geometric `Batch`): one attribute's tensors concatenated along PyG's
//! `__cat_dim__` with each graph's cumulated `__inc__` added (`edge_index` offset by the nodes
//! before it), and the `batch` vector (graph `g` repeated for its node count). Bitwise PyG's
//! `torch.cat` and integer add. Peak memory: the output.

use super::super::core::error::{Error, Result};
use super::super::kernels::math::stack::concat_rows;

/// The shape of `torch.cat(items, dim)`; torch's refusal when the other axes differ.
pub fn cat_shape(shapes: &[&[usize]], dim: usize) -> Result<Vec<usize>> {
    let first = shapes[0];
    if dim >= first.len() {
        return Err(Error::Index(format!(
            "Dimension out of range (expected to be in range of [-{n}, {}], but got {dim})",
            first.len().saturating_sub(1),
            n = first.len()
        )));
    }
    for (k, s) in shapes.iter().enumerate().skip(1) {
        if s.len() != first.len() {
            return Err(Error::Runtime(format!(
                "Tensors must have same number of dimensions: got {} and {}",
                first.len(),
                s.len()
            )));
        }
        if let Some(a) = (0..first.len()).find(|&a| a != dim && s[a] != first[a]) {
            return Err(Error::Runtime(format!(
                "Sizes of tensors must match except in dimension {dim}. Expected size {} but got \
                 size {} for tensor number {k} in the list.",
                first[a], s[a]
            )));
        }
    }
    let mut out = first.to_vec();
    out[dim] = shapes.iter().map(|s| s[dim]).sum();
    Ok(out)
}

/// `torch.cat(items, dim)` of C-contiguous items (element type `T`, shapes checked by
/// [`cat_shape`]) into `dst`.
pub fn cat_into<T: Copy>(
    items: &[&[T]],
    shapes: &[&[usize]],
    dim: usize,
    dst: &mut [T],
) -> Result<()> {
    cat_shape(shapes, dim)?;
    let outer: usize = shapes[0][..dim].iter().product();
    if outer == 0 {
        return Ok(());
    }
    concat_rows(items, outer, dst)
}

/// Add `incs[k]` to every element graph `k` contributed to the concatenation `dst`.
pub fn offset(dst: &mut [i64], shapes: &[&[usize]], dim: usize, incs: &[i64]) -> Result<()> {
    if incs.len() != shapes.len() {
        return Err(Error::Value(format!(
            "{} increments for {} graphs",
            incs.len(),
            shapes.len()
        )));
    }
    let outer: usize = shapes[0][..dim].iter().product();
    let widths: Vec<usize> = shapes.iter().map(|s| s[dim..].iter().product()).collect();
    let mut at = 0;
    for _ in 0..outer {
        for (&w, &inc) in widths.iter().zip(incs) {
            for v in &mut dst[at..at + w] {
                *v = v.wrapping_add(inc);
            }
            at += w;
        }
    }
    Ok(())
}

/// The batch vector: `g` written `counts[g]` times, graph by graph.
pub fn batch_vector(counts: &[usize], dst: &mut [i64]) -> Result<()> {
    let total: usize = counts.iter().sum();
    if dst.len() != total {
        return Err(Error::Value(format!(
            "batch vector holds {}, the graphs have {total} nodes",
            dst.len()
        )));
    }
    let mut at = 0;
    for (g, &c) in counts.iter().enumerate() {
        dst[at..at + c].fill(g as i64);
        at += c;
    }
    Ok(())
}
