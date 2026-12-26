//! The record of a ParaVision raw read, under the names the TWIX and ISMRMRD readers use where the
//! quantity is the same: `kspace_encode_step_1`, `slice`, `repetition`, `tr_us`, `readout_fov_mm`,
//! `encoded_matrix` and so on. A quantity the files do not state is `None`.

use super::bruker::Bruker;
use super::bruker_order::{Line, Order};
use super::dtype::DType;
use super::error::Result;
use super::reader::{Attr, Attrs};

fn list<T>(v: Option<Vec<T>>, f: impl Fn(T) -> Attr) -> Attr {
    v.map_or(Attr::None, |v| Attr::Tuple(v.into_iter().map(f).collect()))
}

fn int(v: Option<i64>) -> Attr {
    v.map_or(Attr::None, Attr::Int)
}

fn text(v: Option<String>) -> Attr {
    v.map_or(Attr::None, Attr::Str)
}

fn u32s(lines: &[Line], f: impl Fn(&Line) -> u32) -> Attr {
    let b = lines.iter().flat_map(|l| f(l).to_ne_bytes()).collect();
    Attr::Array(DType::U32, vec![lines.len()], b)
}

fn i64s(lines: &[Line], f: impl Fn(&Line) -> Option<i64>) -> Attr {
    let v: Option<Vec<i64>> = lines.iter().map(f).collect();
    match v {
        Some(v) => {
            let b = v.iter().flat_map(|k| k.to_ne_bytes()).collect();
            Attr::Array(DType::I64, vec![v.len()], b)
        }
        None => Attr::None,
    }
}

const COUNTERS: [&str; 9] = [
    "kspace_encode_step_1",
    "kspace_encode_step_2",
    "ky",
    "kz",
    "object",
    "slice",
    "contrast",
    "repetition",
    "kspace_center_step",
];

/// The per-line arrays, each `None` when the order of the scans is not known.
fn counters(src: &Bruker, order: &Order) -> Result<[Attr; 9]> {
    let lines = order.counters(src.dims[0].indices())?;
    let (objects, slices) = (src.exp.count("NI", 1)?, src.exp.count("NSLICES", 1)?);
    // `ACQ_obj_order` numbers slices, or the echoes of one slice; a mixture is left to the caller.
    let known = order.has_object_order() || objects == 1;
    let object = || u32s(&lines, |l| l.object);
    let zero = || u32s(&lines, |_| 0);
    let echoes = src.exp.count("ACQ_n_echo_images", 1)?;
    let (slice, contrast) = if known && slices == objects {
        (object(), zero())
    } else if known && slices == 1 && echoes == objects {
        (zero(), object())
    } else {
        (Attr::None, Attr::None)
    };
    let center = order.smallest().map_or(Attr::None, |(y, z)| {
        Attr::Tuple(vec![Attr::Int(-y), Attr::Int(-z)])
    });
    Ok([
        u32s(&lines, |l| l.step1),
        u32s(&lines, |l| l.step2),
        i64s(&lines, |l| l.ky),
        i64s(&lines, |l| l.kz),
        object(),
        slice,
        contrast,
        u32s(&lines, |l| l.repetition),
        center,
    ])
}

/// Milliseconds as whole microseconds, the unit of the TWIX reader's `tr_us` and `te_us`.
fn us(ms: Option<f64>) -> Attr {
    ms.map_or(Attr::None, |t| Attr::Int((t * 1000.0).round() as i64))
}

pub fn attrs(src: &Bruker) -> Result<Attrs> {
    let (acqp, method, s) = (&src.exp.acqp, &src.exp.method, &src.scans);
    let fov = method.floats("PVM_Fov")?;
    let at = |v: &Option<Vec<f64>>, k: usize| v.as_ref().and_then(|v| v.get(k).copied());
    let matrix = method.ints("PVM_Matrix")?;
    let index: Vec<u8> = src.dims[0]
        .indices()
        .flat_map(|l| (l as i64).to_ne_bytes())
        .collect();
    let mut out: Attrs = vec![
        ("source_format".into(), "bruker".into()),
        ("format".into(), src.name.as_str().into()),
        (
            "disk_dtype".into(),
            Attr::Dtype(s.stored.dtype.name().into()),
        ),
        ("samples".into(), Attr::Int(s.stored.samples as i64)),
        ("channels".into(), Attr::Int(s.channels as i64)),
        ("n_kept".into(), Attr::Int(s.count as i64)),
        (
            "software_version".into(),
            text(acqp.string("ACQ_sw_version")?),
        ),
        ("method".into(), text(acqp.string("ACQ_method")?)),
        ("pulse_program".into(), text(acqp.string("PULPROG")?)),
        ("encoding_dimensions".into(), int(acqp.int("ACQ_dim")?)),
        (
            "encoded_matrix".into(),
            list(method.ints("PVM_EncMatrix")?, Attr::Int),
        ),
        (
            "base_resolution".into(),
            int(matrix.as_ref().and_then(|m| m.first().copied())),
        ),
        ("recon_matrix".into(), list(matrix, Attr::Int)),
        ("readout_fov_mm".into(), Attr::from(at(&fov, 0))),
        ("phase_fov_mm".into(), Attr::from(at(&fov, 1))),
        ("recon_fov_mm".into(), list(fov, Attr::Float)),
        (
            "tr_us".into(),
            us(at(&acqp.floats("ACQ_repetition_time")?, 0)),
        ),
        ("te_us".into(), us(at(&acqp.floats("ACQ_echo_time")?, 0))),
        (
            "echo_times_ms".into(),
            list(acqp.floats("ACQ_echo_time")?, Attr::Float),
        ),
        ("flip_deg".into(), Attr::from(acqp.float("ACQ_flip_angle")?)),
        (
            "transmitter_frequency_mhz".into(),
            Attr::from(acqp.float("SFO1")?),
        ),
        (
            "sample_time_us".into(),
            Attr::from(s.bandwidth_hz.map(|h| 1e6 / h)),
        ),
        (
            "group_delay_samples".into(),
            Attr::from(acqp.float("GRPDLY")?.filter(|&d| d >= 0.0)),
        ),
        (
            "patient_position".into(),
            text(acqp.string("ACQ_patient_pos")?),
        ),
        ("slices".into(), int(acqp.int("NSLICES")?)),
        ("objects".into(), int(acqp.int("NI")?)),
        ("repetitions".into(), int(acqp.int("NR")?)),
        ("averages".into(), int(acqp.int("NA")?)),
        (
            "echo_train_length".into(),
            int(acqp.int("ACQ_phase_factor")?),
        ),
        (
            "slice_offset_mm".into(),
            list(acqp.floats("ACQ_slice_offset")?, Attr::Float),
        ),
        (
            "slice_thickness_mm".into(),
            Attr::from(acqp.float("ACQ_slice_thick")?),
        ),
        (
            "imaging_line_index".into(),
            Attr::Array(DType::I64, vec![src.dims[0].count], index),
        ),
        (
            "line_order".into(),
            src.order.as_ref().map_or(Attr::None, |o| o.source.into()),
        ),
    ];
    let values = match &src.order {
        Some(o) => counters(src, o)?,
        None => std::array::from_fn(|_| Attr::None),
    };
    out.extend(COUNTERS.iter().map(|&n| n.to_string()).zip(values));
    out.push(("protocol_text".into(), acqp.text().into()));
    out.push(("method_text".into(), method.text().into()));
    Ok(out)
}
