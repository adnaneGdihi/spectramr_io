//! The probability maps of `WeightedSampler` and `LabelSampler` (`data/volumes/weighted_samplers.py`).

use super::super::core::error::{Error, Result};

pub type Box3 = [(usize, usize); 3];

/// Per axis, the half-open range of voxels that can be a patch centre, `[p / 2, n - (p - 1) / 2)`
/// (the centre of an even size is `p / 2`): what `clear_probability_borders` leaves.
pub fn admissible(shape: [usize; 3], patch: [usize; 3]) -> Result<Box3> {
    if (0..3).any(|a| patch[a] == 0 || patch[a] > shape[a]) {
        return Err(Error::Runtime(format!(
            "Patch size {patch:?} cannot be larger than image size {shape:?}"
        )));
    }
    Ok([0, 1, 2].map(|a| (patch[a] / 2, shape[a] - (patch[a] - 1) / 2)))
}

/// `f(k, inside)` over the flat C-order index `k` of every voxel of `shape`, in order.
fn each_voxel(shape: [usize; 3], b: &Box3, mut f: impl FnMut(usize, bool)) {
    let mut k = 0;
    for x in 0..shape[0] {
        let ix = (b[0].0..b[0].1).contains(&x);
        for y in 0..shape[1] {
            let ixy = ix && (b[1].0..b[1].1).contains(&y);
            for z in 0..shape[2] {
                f(k, ixy && (b[2].0..b[2].1).contains(&z));
                k += 1;
            }
        }
    }
}

/// Zero every voxel of the `(X, Y, Z)` map outside [`admissible`], in place.
pub fn clear_borders<T: Copy + Default>(
    map: &mut [T],
    shape: [usize; 3],
    patch: [usize; 3],
) -> Result<()> {
    let b = admissible(shape, patch)?;
    if map.len() != shape.iter().product::<usize>() {
        return Err(Error::Value(format!(
            "a {shape:?} map has {} voxels",
            map.len()
        )));
    }
    each_voxel(shape, &b, |k, inside| {
        if !inside {
            map[k] = T::default();
        }
    });
    Ok(())
}

/// The cumulative weights of `map` in C order with every voxel outside [`admissible`] counted as
/// 0, into `out` (one entry per voxel); returns the total. `map` holds the first channel.
pub fn cumulative<T: Copy + Into<f64>>(
    map: &[T],
    shape: [usize; 3],
    patch: [usize; 3],
    out: &mut [f64],
) -> Result<f64> {
    let b = admissible(shape, patch)?;
    let n = shape.iter().product::<usize>();
    if map.len() < n || out.len() != n {
        return Err(Error::Value(format!(
            "a {shape:?} map needs {n} voxels and {n} outputs, got {} and {}",
            map.len(),
            out.len()
        )));
    }
    let mut acc = 0.0f64;
    each_voxel(shape, &b, |k, inside| {
        if inside {
            acc += map[k].into();
        }
        out[k] = acc;
    });
    Ok(acc)
}

/// `cumsum(x / x.sum())` of a whole map into `out` (`get_cumulative_distribution_function`).
pub fn normalised_cumulative(x: &[f64], out: &mut [f64]) -> Result<()> {
    if out.len() != x.len() {
        return Err(Error::Value(format!(
            "{} outputs for {} weights",
            out.len(),
            x.len()
        )));
    }
    let total: f64 = x.iter().sum();
    let mut acc = 0.0;
    for (o, &v) in out.iter_mut().zip(x) {
        acc += v / total;
        *o = acc;
    }
    Ok(())
}

/// `LabelSampler.get_probabilities_from_label_map` on a float32 `(C, X, Y, Z)` label map:
/// `labels` pairs each label with its normalised probability. One channel: every interior voxel
/// equal to a label gets `p / count`. Several channels: label `L` names channel `L`, whose interior
/// gets `(p / sum) * value`, then the channels are summed in channel order. Voxels outside the
/// interior are 0. Returns the `(X, Y, Z)` float32 map.
pub fn label_probability(
    label: &[f32],
    channels: usize,
    shape: [usize; 3],
    labels: &[(i64, f32)],
    patch: [usize; 3],
) -> Result<Vec<f32>> {
    let b = admissible(shape, patch)?;
    let n = shape.iter().product::<usize>();
    if label.len() != channels * n || channels == 0 {
        return Err(Error::Value(format!(
            "label map has {} voxels, {channels} channels of {shape:?} need {}",
            label.len(),
            channels * n
        )));
    }
    let mut out = vec![0.0f32; n];
    if channels == 1 {
        for &(l, p) in labels {
            let mut count = 0usize;
            each_voxel(shape, &b, |k, inside| {
                count += usize::from(inside && label[k] == l as f32)
            });
            if count == 0 {
                continue;
            }
            let v = p / count as f32;
            each_voxel(shape, &b, |k, inside| {
                if inside && label[k] == l as f32 {
                    out[k] = v;
                }
            });
        }
        return Ok(out);
    }
    let mut scale: Vec<Option<f32>> = vec![None; channels];
    for &(l, p) in labels {
        let c = usize::try_from(l)
            .ok()
            .filter(|&c| c < channels)
            .ok_or_else(|| {
                Error::Index(format!(
                    "label {l} names no channel of a {channels}-channel label map"
                ))
            })?;
        let ch = &label[c * n..(c + 1) * n];
        let mut sum = 0.0f64;
        each_voxel(shape, &b, |k, inside| {
            if inside {
                sum += f64::from(ch[k]);
            }
        });
        let sum = sum as f32;
        if sum != 0.0 {
            scale[c] = Some(p / sum);
        }
    }
    each_voxel(shape, &b, |k, inside| {
        if inside {
            out[k] = (0..channels)
                .filter_map(|c| scale[c].map(|s| s * label[c * n + k]))
                .fold(0.0f32, |acc, v| acc + v);
        }
    });
    Ok(out)
}
