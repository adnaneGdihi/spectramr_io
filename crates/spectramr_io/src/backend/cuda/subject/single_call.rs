//! Single-output transforms run as Subject stages: the 5-D view of the image, and the stages
//! that check their data (a status vector, and for a masked mode the batch's `<image>.mask`).
//! A stage's `OPS` row names the functions that carry the image dtypes its body reads: float32
//! ([`checked_run`]), or float32 and complex64 ([`complex_run`]).

use super::{Buffers, Dev, SizeCtx, unsupported};
use crate::backend::cuda::transforms as single;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::transforms::device::{self, Call, Plan};
use crate::transforms::project::lesion::{LESION_INPUTS, SyntheticLesion};

const REAL: &[DType] = &[DType::F32];
/// What a stage that only moves values takes (`transforms::geom`, `transforms::temporal`).
const ANY: &[DType] = &[
    DType::F32,
    DType::Bool,
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
    DType::F16,
    DType::BF16,
    DType::F64,
    DType::C64,
    DType::C128,
];
const REAL_OR_COMPLEX: &[DType] = &[DType::F32, DType::C64];

/// A single-output transform that checks its data: the transform's own workspace, and its
/// launch with the status vector.
pub(super) fn checked_bytes(plan: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    single::plain_bytes(&view(call, REAL, plan)?.call())
}

pub(super) fn checked_run(dev: &Dev, plan: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    launch(dev, plan, &view(call, REAL, plan)?, bufs)
}

/// [`checked_bytes`] and [`checked_run`] of a transform whose body also reads complex64.
pub(super) fn complex_bytes(plan: &Plan, call: &Call, _: &SizeCtx) -> Result<usize> {
    single::plain_bytes(&view(call, REAL_OR_COMPLEX, plan)?.call())
}

pub(super) fn complex_run(dev: &Dev, plan: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    launch(dev, plan, &view(call, REAL_OR_COMPLEX, plan)?, bufs)
}

fn launch(dev: &Dev, plan: &Plan, c: &SingleCall, bufs: &Buffers) -> Result<()> {
    // A masked mode's `<image>.mask` is the plan's second read (`device::masked::read`).
    let mask = if plan.reads.len() > 1 {
        bufs.inputs[1]
    } else {
        0
    };
    single::apply_status(
        &c.call(),
        (dev.ordinal, dev.l.stream()),
        (bufs.inputs[0], mask, bufs.outputs[0]),
        bufs.workspace,
        (bufs.status, (0, 0, 0)), // `launch` folds this call's status
    )
}

/// The image's dtype, one of those the transform's body `takes`.
fn dtype_of(call: &Call, takes: &[DType]) -> Result<DType> {
    if !single::names().contains(&call.name) {
        return Err(unsupported(call.name));
    }
    let d = device::input(call, call.image)?.dtype;
    if !takes.contains(&d) {
        let names: Vec<&str> = takes.iter().map(|t| t.name()).collect();
        return Err(Error::Unsupported(format!(
            "{} on the device takes a {} image, got {}",
            call.name,
            names.join(" or "),
            d.name()
        )));
    }
    Ok(d)
}

fn takes(call: &Call) -> &'static [DType] {
    match call.name {
        "Flip"
        | "RandomFlip"
        | "FrameGather"
        | "PhaseShiftTransform"
        | "TemporalFlipTransform"
        | "FrameDropoutTransform" => ANY,
        _ => REAL,
    }
}

pub(super) fn single_plan(call: &Call) -> Result<Plan> {
    dtype_of(call, takes(call))?;
    device::single(call)
}

/// The single-output call on the 5-D view of `image`.
pub(super) struct SingleCall<'a> {
    src: &'a Call<'a>,
    shape: [usize; 5],
    dtypes: (DType, DType),
    /// Stream keys the call did not give and the stage derives from the items' metadata.
    keyed: Option<Vec<u64>>,
}

impl SingleCall<'_> {
    pub(super) fn call(&self) -> single::Call<'_> {
        single::Call {
            name: self.src.name,
            shape: self.shape,
            dtypes: self.dtypes,
            items: self.src.items,
            seeds: self.src.seeds.or(self.keyed.as_deref()),
            image: self.src.image,
        }
    }
}

pub(super) fn single_call<'a>(call: &'a Call<'a>) -> Result<SingleCall<'a>> {
    view(call, takes(call), &single_plan(call)?)
}

fn view<'a>(call: &'a Call<'a>, takes: &[DType], plan: &Plan) -> Result<SingleCall<'a>> {
    let read = dtype_of(call, takes)?;
    let x = device::input(call, call.image)?;
    Ok(SingleCall {
        src: call,
        shape: device::image5(call.name, call.image, x)?,
        dtypes: (read, plan.outputs[0].dtype),
        keyed: match call.name {
            "SyntheticLesionTransform" => lesion_keys(call)?,
            _ => None,
        },
    })
}

/// `SyntheticLesion::item_stream`'s keys; None when an item has no `file_id` (its body then needs
/// the `seed` option).
fn lesion_keys(call: &Call) -> Result<Option<Vec<u64>>> {
    if let Some(key) = LESION_INPUTS.into_iter().find(|k| {
        device::has(call, k) || (0..call.meta.len()).any(|i| device::meta(call, i, k).is_some())
    }) {
        return Err(Error::Unsupported(format!(
            "SyntheticLesionTransform on the device has no path for {key:?}"
        )));
    }
    let known = |k: usize| device::meta(call, k, "file_id").is_some();
    if !(0..call.items.len()).all(known) {
        return Ok(None);
    }
    let key = |k: usize| {
        let stage: SyntheticLesion = device::build(call.items[k].clone())?;
        let item = (
            device::meta(call, k, "file_id"),
            device::meta(call, k, "slice_index"),
        );
        Ok(stage.item_stream(item)?.seed())
    };
    (0..call.items.len())
        .map(key)
        .collect::<Result<_>>()
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::super::ops::OPS;
    use super::*;
    use crate::core::meta::Meta;
    use crate::transforms::device::TensorDesc;

    fn bytes(name: &str, dtype: DType, opts: &[(&str, Meta)]) -> Result<usize> {
        let shape = vec![2, 2, 9, 7, 5];
        let inputs = [("input".to_string(), TensorDesc { shape, dtype })];
        let item: Vec<_> = (opts.iter())
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        let call = Call {
            name,
            inputs: &inputs,
            items: &[item.clone(), item],
            meta: &[],
            seeds: None,
            image: "input",
            res: &[],
            prepared: Default::default(),
        };
        let plan = device::describe(&call)?.expect("a described stage");
        let row = OPS.iter().find(|o| o.0 == name).expect("a device body");
        (row.1)(&plan, &call, &SizeCtx { ordinal: 0 })
    }

    #[test]
    fn complex64_reaches_only_a_body_whose_row_reads_it() {
        let text = |v: &str| Meta::Str(v.into());
        let norm = [
            ("strategy", text("zscore")),
            ("eps", Meta::Float(1e-8)),
            ("out_range", Meta::List(vec![Meta::Int(0), Meta::Int(1)])),
            ("percentile", Meta::None),
            ("clamp", Meta::None),
            ("min_scale", Meta::None),
            ("source", text("test")),
            ("zero_std", text("add_eps")),
            ("magnitude", text("owner_layouts")),
        ];
        let image = |d| bytes("ImageNormalizationTransform", d, &norm);
        assert_eq!(image(DType::F32).unwrap(), image(DType::C64).unwrap());
        for (r, want) in [
            (
                image(DType::C128),
                "takes a float32 or complex64 image, got complex128",
            ),
            (
                bytes("ZNormalization", DType::C64, &[]),
                "ZNormalization on the device takes a float32 image, got complex64",
            ),
        ] {
            let e = r.unwrap_err().to_string();
            assert!(e.contains(want), "{e}");
        }
    }
}
