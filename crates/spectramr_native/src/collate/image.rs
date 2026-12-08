//! `ImageCollateStrategy`: per batch key, stack items of equal shape or centre-pad them to the
//! batch maximum (`F.pad(mode="constant", value)`), record `<key>_padding`, then squeeze a
//! trailing depth of 1 or fold depth into the batch axis (`flatten_3d_to_2d`), and refuse
//! non-finite values. Plans only; [`super::column::write`] moves the bytes.
//! Equivalence: bitwise with the owner (tests/unit/data/plane/collation). Peak memory: one pad map
//! per padded item and axis (an `isize` per output index).

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::math::gather::identity_maps;
use super::super::kernels::math::stack::{Stacked, stackable};
use super::super::sample::pyrepr;
use super::column::{Column, Place, fill_bytes, pad_maps};
use super::finite::{self, Bad};

/// `(before, after)` per axis of one padded item; `None` for an item already at the maximum.
pub type PadRecord = Vec<Option<Vec<(usize, usize)>>>;

#[derive(Clone, Debug, PartialEq)]
pub struct ImageOptions {
    /// `None`: a constant pad. `Some(mode)`: a torch mode that cannot pad every axis.
    pub torch_mode: Option<String>,
    pub value: f64,
    pub allow_variable_shapes: bool,
    pub squeeze_depth_dim: bool,
    pub flatten_3d_to_2d: bool,
    pub validate_nans: bool,
    pub raise_unequal: bool,
}

impl ImageOptions {
    /// The owner's constructor arguments; an unknown mode or extent policy raises here.
    pub fn new(padding_mode: &str, value: f64, on_unequal_extent: &str) -> Result<ImageOptions> {
        let raise_unequal = match on_unequal_extent {
            "pad" => false,
            "raise" => true,
            other => {
                return Err(Error::Value(format!(
                    "Unknown on_unequal_extent {}; valid: ['pad', 'raise'].",
                    pyrepr::string(other)
                )));
            }
        };
        let torch_mode = match padding_mode {
            "zeros" | "constant" => None,
            "reflect" | "replicate" | "circular" => Some(padding_mode.to_owned()),
            other => {
                return Err(Error::Value(format!(
                    "Unknown padding_mode {}; valid: ['circular', 'constant', 'reflect', \
                     'replicate', 'zeros'].",
                    pyrepr::string(other)
                )));
            }
        };
        Ok(ImageOptions {
            torch_mode,
            value,
            allow_variable_shapes: false,
            squeeze_depth_dim: false,
            flatten_3d_to_2d: false,
            validate_nans: true,
            raise_unequal,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum KeyPlan {
    /// One stacked tensor; `check_shape` is the shape the non-finite check reports.
    Tensor {
        col: Column,
        record: Option<PadRecord>,
        check_shape: Vec<usize>,
        repeat: u64,
    },
    /// `allow_variable_shapes` with unequal shapes: the items as a list plus `<key>_shapes`.
    Variable,
}

fn ints(v: &[usize]) -> String {
    pyrepr::tuple(&v.iter().map(|&d| d as f64).collect::<Vec<_>>(), true)
}

fn torch_pad_error(ndim: usize) -> Error {
    Error::Unsupported(format!(
        "Padding size {} is not supported for {ndim}D input tensor.\nSupported combinations for \
         non-constant padding:\n  - 2D or 3D input: padding size = 2 (pads last dimension)\n  - \
         3D or 4D input: padding size = 4 (pads last 2 dimensions)\n  - 4D or 5D input: padding \
         size = 6 (pads last 3 dimensions)",
        2 * ndim
    ))
}

/// The plan of one key from its items' shapes (the parent of `slab` included).
pub fn plan_key(key: &str, shapes: &[&[usize]], o: &ImageOptions) -> Result<KeyPlan> {
    let n = shapes.len();
    let first = shapes[0];
    let equal = shapes.iter().all(|s| *s == first);
    let (mut col, record) = if equal {
        (Column::stacked(n, first), None)
    } else if o.allow_variable_shapes {
        return Ok(KeyPlan::Variable);
    } else {
        if shapes.iter().any(|s| s.len() != first.len()) {
            stackable(Stacked::Tensors, &[], shapes)?;
        }
        let channels: std::collections::BTreeSet<usize> =
            shapes.iter().filter_map(|s| s.first().copied()).collect();
        if channels.len() > 1 {
            let list: Vec<String> = channels.iter().map(usize::to_string).collect();
            return Err(Error::Value(format!(
                "Batch key {} mixes channel counts [{}]. Channels are physical (coils / \
                 contrasts), so padding them to a common size aligns element c of one sample \
                 against a different element c of another — and centre padding additionally \
                 SHIFTS the indices. Group samples by receive array, or compress coils to a fixed \
                 rank before collation.",
                pyrepr::string(key),
                list.join(", ")
            )));
        }
        if o.raise_unequal {
            let set: std::collections::BTreeSet<&[usize]> = shapes.iter().copied().collect();
            let list: Vec<String> = set.into_iter().map(ints).collect();
            return Err(Error::Value(format!(
                "Training batch key {} mixes spatial extents [{}]. Padding them would feed zeros \
                 to the loss as real pixels (training has no un-pad step). Fix the extents \
                 (data.crop_or_pad, data.resample, batch_size 1) or set \
                 data.collation.train_unequal_extents: pad.",
                pyrepr::string(key),
                list.join(", ")
            )));
        }
        if o.torch_mode.is_some() {
            return Err(torch_pad_error(first.len()));
        }
        let max: Vec<usize> = (0..first.len())
            .map(|a| shapes.iter().map(|s| s[a]).max().unwrap_or(0))
            .collect();
        let mut places = Vec::with_capacity(n);
        let mut record = Vec::with_capacity(n);
        for s in shapes {
            if *s == max.as_slice() {
                places.push(Place::copy());
                record.push(None);
                continue;
            }
            let widths: Vec<(usize, usize)> = s
                .iter()
                .zip(&max)
                .map(|(&have, &m)| ((m - have) / 2, m - have - (m - have) / 2))
                .collect();
            places.push(Place::gather(pad_maps(s, &widths)?));
            record.push(Some(widths));
        }
        let col = Column {
            slot: max,
            places,
            merge_leading: false,
        };
        (col, Some(record))
    };
    if col.slot.len() == 4 {
        if o.squeeze_depth_dim && col.slot[3] == 1 {
            col.slot.pop();
        } else if o.flatten_3d_to_2d {
            col.slot = vec![col.slot[3], col.slot[0], col.slot[1], col.slot[2]];
            col.merge_leading = true;
            for p in &mut col.places {
                p.perm = Some(vec![3, 0, 1, 2]);
            }
        }
    }
    let check_shape = col.out_shape();
    Ok(KeyPlan::Tensor {
        col,
        record,
        check_shape,
        repeat: 1,
    })
}

/// The depth folded into the batch axis by `flatten_3d_to_2d` (the last flattened key's), or 1.
pub fn folded_depth(plans: &[KeyPlan]) -> usize {
    plans
        .iter()
        .rev()
        .find_map(|p| match p {
            KeyPlan::Tensor { col, .. } if col.merge_leading => Some(col.slot[0]),
            _ => None,
        })
        .unwrap_or(1)
}

/// `repeat_interleave(depth)` of every 1-D or 2-D key with one row per sample, as the owner
/// expands per-sample records after folding depth; `item_shapes[k]` are key k's items' shapes.
pub fn repeat_records(plans: &mut [KeyPlan], item_shapes: &[Vec<Vec<usize>>], n: usize) {
    let depth = folded_depth(plans);
    if depth <= 1 {
        return;
    }
    for (plan, shapes) in plans.iter_mut().zip(item_shapes) {
        let KeyPlan::Tensor {
            col,
            check_shape,
            repeat,
            ..
        } = plan
        else {
            continue;
        };
        let out = col.out_shape();
        if col.merge_leading || !(1..=2).contains(&out.len()) || out[0] != n {
            continue;
        }
        for (p, s) in col.places.iter_mut().zip(shapes) {
            let mut maps = p.maps.take().unwrap_or_else(|| identity_maps(s));
            maps.insert(0, vec![0; depth]);
            p.view = Some(std::iter::once(1).chain(s.iter().copied()).collect());
            p.maps = Some(maps);
        }
        col.slot.insert(0, depth);
        col.merge_leading = true;
        *check_shape = col.out_shape();
        *repeat = depth as u64;
    }
}

/// The owner's final check of one key, counted on the items before they are written: each
/// item's NaN and infinities times the repeat, plus the fill's where it is not finite.
pub fn check_finite(
    key: &str,
    plan: &KeyPlan,
    items: &[&[u8]],
    dt: DType,
    value: f64,
    threads: usize,
) -> Result<()> {
    let KeyPlan::Tensor {
        col,
        check_shape,
        repeat,
        ..
    } = plan
    else {
        return Ok(());
    };
    let mut bad = Bad::default();
    for it in items {
        match finite::count(dt, it, threads) {
            Some(b) => bad = bad + b.times(*repeat),
            None => return Ok(()),
        }
    }
    if col.has_fill() {
        let f = fill_bytes(dt, value)?;
        if let Some(fb) = finite::count(dt, &f, 1) {
            bad = bad + fb.times(col.fill_count() as u64);
        }
    }
    if bad.nonfinite == 0 {
        return Ok(());
    }
    let numel = check_shape.iter().product();
    Err(finite::refuse(
        key,
        bad,
        numel,
        items.len(),
        check_shape,
        dt,
    ))
}
