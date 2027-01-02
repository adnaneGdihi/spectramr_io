//! Calibrated ESPIRiT maps on CUDA tensors: the `ESPIRiTSensitivityTransform` stage's kernels
//! (`subject::coils::espirit`) driven as a function, then `pi_unit_rss`, the owner's last step;
//! [`Raw`] stops before it (`estimate_csm_espirit`'s soft-weighted maps) and takes that owner's
//! other keywords and subspace outputs. complex64 only, as the host's; the stage's status codes
//! fold into the caller's record and nothing synchronises. The k-space is read as given (a
//! log-scaled one is decompressed by the caller first); the stage's magnitude and ACS-fraction
//! outputs land in scratch of the workspace.

use super::{MODULE, u};
use crate::backend::cuda::runtime::common::{aligned, grid_stride};
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::backend::cuda::status::Record;
use crate::backend::cuda::subject::{self, Buffers, Extents};
use crate::coils::calibrated::{Calibrated, Method};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::transforms::device::espirit::estimate_plan;
use crate::transforms::device::{Call, Output, Plan, TensorDesc};

const STAGE: &str = "ESPIRiTSensitivityTransform";
const KEY: &str = "kspace";

/// The raw maps' keywords beyond [`Calibrated`]'s.
#[derive(Clone, Copy, Debug)]
pub struct Raw {
    pub sigma_threshold: f64,
    pub max_n_keep: Option<usize>,
    pub phase_ref_coil: usize,
    /// `(null_projector (B, H, W, C, C) complex64, leading (B, H, W), second (B, H, W) float32)`
    /// device addresses.
    pub subspace: Option<[u64; 3]>,
}

/// The stage call of a `(B, C, H, W)` complex64 k-space: one item per slice of the batch.
struct Parts {
    inputs: Vec<(String, TensorDesc)>,
    items: Vec<Vec<(String, Meta)>>,
}

impl Parts {
    fn new(shape: [usize; 4]) -> Self {
        let desc = TensorDesc {
            shape: shape.to_vec(),
            dtype: DType::C64,
        };
        Parts {
            inputs: vec![(KEY.into(), desc)],
            items: vec![Vec::new(); shape[0]],
        }
    }

    fn call(&self) -> Call<'_> {
        Call {
            name: STAGE,
            inputs: &self.inputs,
            items: &self.items,
            meta: &self.items,
            seeds: None,
            image: KEY,
            res: &[],
            prepared: Default::default(),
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
    [b, c, h, w]: [usize; 4],
    cal: &Calibrated,
    device: i32,
) -> Result<(Plan, Layout)> {
    if cal.method != Method::Espirit {
        return Err(Error::Unsupported(format!(
            "the ESPIRiT kernels do not compute {:?}",
            cal.method
        )));
    }
    for v in [b * c, h * w, 2 * b] {
        u(v);
    }
    let p = estimate_plan(
        KEY,
        vec![b, c, h, w, 1],
        (0, false),
        cal.window(h, w)?,
        cal.kernel_size,
        cal.eigen_threshold,
    )?;
    let need = subject::bytes_of(&p, &parts.call(), device)?;
    Ok((p, layout(need, [b, c, h, w])))
}

/// Workspace bytes of the maps of complex64 `shape` `(B, C, H, W)` k-space on `device`.
pub fn espirit_workspace(shape: [usize; 4], cal: &Calibrated, device: i32) -> Result<usize> {
    Ok(planned(&Parts::new(shape), shape, cal, device)?.1.bytes)
}

/// The ESPIRiT maps of the complex64 device k-space at `kspace` into `out` (same shape), unit
/// coil RSS, or the soft-weighted maps and subspace of `raw`, on `device`'s `stream`. `work` is a
/// 256-aligned workspace of at least [`espirit_workspace`] bytes; `out` must not overlap `kspace`
/// or `work`. `record` receives the stage's per-slice data checks (a non-finite calibration
/// matrix, an eigensolver that did not converge) for `gpu_status.check`.
pub fn espirit_device(
    (kspace, out): (u64, u64),
    shape: [usize; 4],
    cal: &Calibrated,
    raw: Option<&Raw>,
    (device, stream): (i32, u64),
    work: (u64, usize),
    record: Record,
) -> Result<()> {
    let parts = Parts::new(shape);
    let (mut p, at) = planned(&parts, shape, cal, device)?;
    if work.1 < at.bytes || !work.0.is_multiple_of(256) {
        return Err(Error::Value(format!(
            "espirit workspace of {} bytes at {:#x}, the maps need {} bytes 256-aligned",
            work.1, work.0, at.bytes
        )));
    }
    let [b, c, h, w] = shape;
    let n = b * c * h * w;
    let at_work = |o: usize| work.0 + o as u64;
    let mut outs = vec![out, at_work(at.sens), at_work(at.frac)];
    let mut ext = vec![(n * 8, "complex64"), (n * 4, "float32"), (b * 4, "float32")];
    if let Some(r) = raw {
        if r.phase_ref_coil >= c || !r.sigma_threshold.is_finite() || r.sigma_threshold < 0.0 {
            return Err(Error::Value(
                "phase_ref_coil must be a coil and sigma_threshold >= 0".into(),
            ));
        }
        p.params[12] = r.sigma_threshold * r.sigma_threshold;
        p.params[13] =
            r.max_n_keep
                .map_or(u32::MAX, |m| u32::try_from(m).unwrap_or(u32::MAX)) as f64;
        p.params[14] = r.phase_ref_coil as f64;
        if let Some(sub) = r.subspace {
            if c < 2 {
                return Err(Error::Value(
                    "the subspace outputs need two coils or more".into(),
                ));
            }
            let rows = [
                ("null_projector", vec![b, h, w, c, c], DType::C64),
                ("leading", vec![b, h, w], DType::F32),
                ("second", vec![b, h, w], DType::F32),
            ];
            for ((key, shape, dtype), ptr) in rows.into_iter().zip(sub) {
                ext.push((shape.iter().product::<usize>() * dtype.size(), dtype.name()));
                p.outputs.push(Output {
                    key: key.into(),
                    shape,
                    dtype,
                });
                outs.push(ptr);
            }
        }
    }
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
    if raw.is_some() {
        return Ok(());
    }
    let l = Launch::new(&MODULE, device, stream)?;
    let mut a = [
        Arg::P(out),
        u(b),
        u(c),
        Arg::L((h * w) as u64),
        Arg::F(cal.eps as f32),
    ];
    l.run("pi_unit_rss", grid_stride(b * h * w), 256, &mut a)
}
