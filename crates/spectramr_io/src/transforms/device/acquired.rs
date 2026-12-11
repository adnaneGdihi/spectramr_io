//! `AcquiredMeasurement` on a batch (host: `project::acquired`): reads `kspace_raw`, else
//! `kspace`; writes `input` and `measured_kspace` (two copies of it) and `mask`, the float32
//! `(B, 1, n1, n2, D)` label of each slice's acquired phase-encode lines. Complex k-space as is;
//! real k-space is Re/Im-interleaved coils (an odd count raises, as the host).
//!
//! Status per item: 1 when a slice acquired no line, 2 when the declared phase-encode axis is
//! the readout (the host's two data checks, in its order; 3 for `phase_encode_axis=-2`).
//! Params: `[pe_last]`; `phase_encode_axis` is read through the stage's own `Spec`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::acquired::AcquiredMeasurement;
use super::{Call, Plan, built_shared, has, image5, input, mask_like, same_as};

pub const NO_LINE: i32 = 1;
pub const SWAPPED_LAST: i32 = 2;
pub const SWAPPED_FIRST: i32 = 3;

pub const REASONS: super::Reasons = &[
    (
        NO_LINE,
        NO_LINE,
        "a slice acquired no phase-encode line (all zero)",
    ),
    (
        SWAPPED_LAST,
        SWAPPED_LAST,
        "phase_encode_axis=-1 is fully acquired beside empty readout lines",
    ),
    (
        SWAPPED_FIRST,
        SWAPPED_FIRST,
        "phase_encode_axis=-2 is fully acquired beside empty readout lines",
    ),
];

pub fn describe(call: &Call) -> Result<Plan> {
    let key = if has(call, "kspace_raw") {
        "kspace_raw"
    } else if has(call, "kspace") {
        "kspace"
    } else {
        return Err(Error::Value(
            "An acquired measurement reads the file's k-space, and the subject carries none."
                .into(),
        ));
    };
    let x = input(call, key)?;
    let d = image5(call.name, key, x)?;
    match x.dtype {
        DType::C64 | DType::C128 => {}
        DType::F32 | DType::F64 if d[1] % 2 == 0 => {}
        DType::F32 | DType::F64 => {
            return Err(Error::Value(format!(
                "An acquired measurement needs multi-coil k-space; {} real channels is an odd \
                 count, a combined image.",
                d[1]
            )));
        }
        t => {
            return Err(Error::Type(format!(
                "an acquired measurement reads float or complex k-space, not {}",
                t.name()
            )));
        }
    }
    let pe_last = built_shared(call, |o: &AcquiredMeasurement| o.pe_last)?;
    Ok(Plan {
        warnings: Vec::new(),
        host: Vec::new(),
        drops: Vec::new(),
        like: vec![
            super::like("input", key, "intensity"),
            super::like("measured_kspace", key, "intensity"),
            super::like("mask", key, "label"),
        ],
        reads: vec![key.into()],
        outputs: vec![
            same_as("input", x),
            same_as("measured_kspace", x),
            mask_like("mask", x),
        ],
        tables: Vec::new(),
        status: true,
        params: vec![f64::from(u8::from(pe_last))],
    })
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    let swapped = |pe: i32, ro: i32| {
        format!(
            "{file_id}: every line along phase_encode_axis={pe} is acquired while the axis {ro} \
             has empty lines; the declared phase-encode axis is the readout. Measure it with \
             scripts/physics/measure_phase_encode_axis.py."
        )
    };
    match code {
        NO_LINE => format!("{file_id}: a slice acquired no phase-encode line (all zero)."),
        SWAPPED_LAST => swapped(-1, -2),
        SWAPPED_FIRST => swapped(-2, -1),
        c => format!("{file_id}: AcquiredMeasurement status {c}"),
    }
}
