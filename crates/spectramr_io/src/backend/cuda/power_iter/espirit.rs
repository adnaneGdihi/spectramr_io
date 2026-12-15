//! Calibrated ESPIRiT maps on CUDA tensors: the `ESPIRiTSensitivityTransform` stage's kernels
//! (`subject::coils::espirit`) driven as a function, then `pi_unit_rss`, the owner's last step.
//! complex64 only, as the host's; the stage's status codes fold into the caller's record and
//! nothing synchronises. The k-space is read as given (a log-scaled one is decompressed by the
//! caller first); the stage's magnitude and ACS-fraction outputs land in scratch of the workspace.

use super::{MODULE, blocks};
use crate::backend::cuda::runtime::common::{aligned, u_checked};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::backend::cuda::status::Record;
use crate::backend::cuda::subject::{self, Buffers, Extents};
use crate::coils::calibrated::{Calibrated, Method};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::transforms::device::{Call, TensorDesc};

const STAGE: &str = "ESPIRiTSensitivityTransform";
const KEY: &str = "kspace";

/// The stage call of a `(B, C, H, W)` complex64 k-space: one item per slice of the batch.
struct Parts {
    inputs: Vec<(String, TensorDesc)>,
    items: Vec<Vec<(String, Meta)>>,
    meta: Vec<Vec<(String, Meta)>>,
}

impl Parts {
    fn new(shape: [usize; 4], cal: &Calibrated) -> Result<Self> {
        if cal.method != Method::Espirit || cal.acs.0 != cal.acs.1 {
            return Err(Error::Unsupported(format!(
                "the ESPIRiT stage kernels take a square acs_size, got {:?} for {:?}",
                cal.acs, cal.method
            )));
        }
        cal.window(shape[2], shape[3])?;
        let int = |v: usize| Meta::Int(v as i64);
        let item = vec![
            ("acs_size".to_owned(), int(cal.acs.0)),
            ("kernel_size".to_owned(), int(cal.kernel_size)),
            (
                "eigen_threshold".to_owned(),
                Meta::Float(cal.eigen_threshold),
            ),
            ("keys".to_owned(), Meta::List(vec![Meta::Str(KEY.into())])),
            ("strict".to_owned(), Meta::Bool(true)),
        ];
        let desc = TensorDesc {
            shape: shape.to_vec(),
            dtype: DType::C64,
        };
        Ok(Parts {
            inputs: vec![(KEY.into(), desc)],
            items: vec![item; shape[0]],
            meta: vec![Vec::new(); shape[0]],
        })
    }

    fn call(&self) -> Call<'_> {
        Call {
            name: STAGE,
            inputs: &self.inputs,
            items: &self.items,
            meta: &self.meta,
            seeds: None,
            image: KEY,
            res: &[],
        }
    }
}

/// The workspace's parts, each 256-aligned: the stage's, its status cells, the magnitude and the
/// ACS fraction it writes.
struct Layout {
    need: usize,
    status: usize,
    status_bytes: usize,
    sens: usize,
    frac: usize,
    bytes: usize,
}

fn layout(need: usize, [b, c, h, w]: [usize; 4]) -> Layout {
    let status_bytes = 8 * b.div_ceil(2) + 16 * b;
    let status = aligned(need.max(1));
    let sens = status + aligned(status_bytes);
    let frac = sens + aligned(b * c * h * w * 4);
    Layout {
        need: need.max(1),
        status,
        status_bytes,
        sens,
        frac,
        bytes: frac + aligned(b * 4),
    }
}

fn planned(
    parts: &Parts,
    shape: [usize; 4],
    device: i32,
) -> Result<(crate::transforms::device::Plan, Layout)> {
    for v in [shape[0] * shape[1], shape[2] * shape[3], 2 * shape[0]] {
        u_checked(v)?;
    }
    let (p, need) = subject::plan(&parts.call(), device)?;
    Ok((p, layout(need, shape)))
}

/// Workspace bytes of the maps of complex64 `shape` `(B, C, H, W)` k-space on `device`.
pub fn espirit_workspace(shape: [usize; 4], cal: &Calibrated, device: i32) -> Result<usize> {
    Ok(planned(&Parts::new(shape, cal)?, shape, device)?.1.bytes)
}

/// The ESPIRiT maps of the complex64 device k-space at `kspace` into `out` (same shape), unit
/// coil RSS, on `device`'s `stream`. `work` is a 256-aligned workspace of at least
/// [`espirit_workspace`] bytes; `out` must not overlap `kspace` or `work`. `record` receives the
/// stage's per-slice data checks (a non-finite calibration matrix, an eigensolver that did not
/// converge) for `gpu_status.check`.
pub fn espirit_device(
    (kspace, out): (u64, u64),
    shape: [usize; 4],
    cal: &Calibrated,
    (device, stream): (i32, u64),
    work: (u64, usize),
    record: Record,
) -> Result<()> {
    let parts = Parts::new(shape, cal)?;
    let (p, at) = planned(&parts, shape, device)?;
    if work.1 < at.bytes || !work.0.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "espirit workspace of {} bytes at {:#x}, the maps need {} bytes 256-aligned",
            work.1, work.0, at.bytes
        )));
    }
    let [b, c, h, w] = shape;
    let n = b * c * h * w;
    let at_work = |o: usize| work.0 + o as u64;
    let outs = [out, at_work(at.sens), at_work(at.frac)];
    let ext = [(n * 8, "complex64"), (n * 4, "float32"), (b * 4, "float32")];
    let bufs = Buffers {
        inputs: &[kspace],
        outputs: &outs,
        status: at_work(at.status),
        workspace: (work.0, at.need),
        record,
        extents: Some(Extents {
            inputs: &[(n * 8, "complex64")],
            outputs: &ext,
            status: at.status_bytes,
        }),
    };
    subject::apply(&parts.call(), (device, stream), &bufs, (&p, at.need))?;
    let l = Launch::new(&MODULE, device, stream)?;
    let mut a = [
        Arg::P(out),
        u_checked(b)?,
        u_checked(c)?,
        Arg::L((h * w) as u64),
        Arg::F(cal.eps as f32),
    ];
    l.run("pi_unit_rss", blocks(b * h * w), 256, &mut a)
}
