//! Stage transforms on whole batches already on a CUDA device (`--features cuda`): torch owns the
//! input, the output, a workspace tensor and the stream; this enqueues NVRTC kernels and cuFFT
//! transforms on that stream and never synchronises, allocates or copies to the host.
//!
//! A batch is `(B, C, X, Y, Z)` float32 (`ImageNormalizationTransform` also takes complex64), one
//! item per subject image (torchio's `(C, X, Y, Z)`).
//! Each item's parameters are its deterministic twin's options (what a random stage records:
//! `Ghosting`'s `num_ghosts`, `BiasField`'s `coefficients`, ...), read through that stage's own
//! `Spec`, and each op takes the host kernel's plan (`restored`, `spike_voxels`, `ramp`,
//! `bias_terms`), so what an op computes has one owner. `RandomRicianNoise` takes its item's
//! stream key (`plane_draw_seed`) and draws on the device at the host's counters. Values match the
//! host stage to the FFT's rounding (cuFFT against rustfft) and CUDA's double `exp`/`log`/`sincos`
//! against libm. An op without a device body raises; nothing falls back to the host.

mod affine;
mod blur;
mod common;
mod compact;
mod elastic;
mod gauss;
mod geom;
mod image_norm;
mod intensity;
pub(crate) mod lanec;
mod lesion;
mod ops;
mod otsu;
mod pad;
mod reduce;
mod resample;
pub(crate) use resample::sample as rs_sample;
pub(crate) mod resample_fn;
mod rescale;
mod rescale_masked;
mod temporal;

use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::backend::cuda::status;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;

pub(crate) static MODULE: Module = Module {
    name: "stage.cu",
    source: concat!(
        include_str!("../runtime/rng.cu"),
        include_str!("../runtime/select.cu"),
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/powpos.cu"),
        include_str!("../runtime/cplx.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("stage.cu"),
        include_str!("blur.cu"),
        include_str!("lesion.cu")
    ),
    kernels: &[
        "tf_rician",
        "tf_bias",
        "tf_lift",
        "tf_ghost",
        "tf_real",
        "tf_peak",
        "tf_spike",
        "tf_normal64",
        "tf_blur",
        "q_init_count",
        "q_hist",
        "q_pick",
        "ls_partial",
        "ls_mean",
        "ls_keys",
        "ls_quantile",
        "ls_synth",
        "ls_norm",
    ],
};

pub(super) const RBLK: usize = 256;
pub(super) use crate::backend::cuda::runtime::common::BLOCK;

/// One call: the stage, the batch shape, each item's options and the items' stream keys.
pub struct Call<'a> {
    pub name: &'a str,
    pub shape: [usize; 5],
    /// What `x` and `out` hold: float32 both, but for a body that also reads complex64.
    pub dtypes: (DType, DType),
    pub items: &'a [Vec<(String, Meta)>],
    pub seeds: Option<&'a [u64]>,
    /// The image name a per-image option map is read at.
    pub image: &'a str,
}

/// An op's device body on `(x, out)`.
pub(super) type Run = fn(&Dev, &Call, (u64, u64)) -> Result<()>;

/// What an op needs from the workspace besides its tables.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Needs {
    Plain,
    Spectrum,
}

const OPS: &[(&str, Needs, Run)] = &[
    ("RandomRicianNoise", Needs::Plain, ops::rician),
    ("BiasField", Needs::Plain, ops::bias),
    ("Ghosting", Needs::Spectrum, ops::ghosting),
    ("Spike", Needs::Spectrum, ops::spike),
    ("RandomMotionBlur", Needs::Plain, blur::blur),
    ("ElasticDeformation", Needs::Plain, elastic::elastic),
    ("RandomElasticDeformation", Needs::Plain, elastic::elastic),
    ("SyntheticLesionTransform", Needs::Plain, lesion::lesion),
];

/// The stage names the device runs.
pub fn names() -> Vec<&'static str> {
    OPS.iter().chain(lanec::OPS).map(|o| o.0).collect()
}

fn lookup(name: &str) -> Result<(Needs, Run)> {
    OPS.iter()
        .chain(lanec::OPS)
        .find(|o| o.0 == name)
        .map(|o| (o.1, o.2))
        .ok_or_else(|| {
            Error::Unsupported(format!(
                "{name} has no CUDA stage yet; the device runs {:?} (the plane runs every stage \
                 on the host)",
                names()
            ))
        })
}

/// Byte offsets into the caller's workspace, each 256-byte aligned: the complex spectrum, the
/// host tables, the peak partials and the cuFFT work area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub spec: usize,
    pub tab: usize,
    pub tab_bytes: usize,
    pub part: usize,
    pub fft: usize,
    pub fft_bytes: usize,
    pub bytes: usize,
}

/// The transformed dims of one channel: the spatial axes longer than one (at least one axis).
pub(super) fn fft_dims(shape: [usize; 5]) -> Vec<usize> {
    let d: Vec<usize> = shape[2..].iter().copied().filter(|&n| n > 1).collect();
    if d.is_empty() { vec![1] } else { d }
}

fn layout(l: &Launch, ordinal: i32, call: &Call, needs: Needs, tab_bytes: usize) -> Result<Layout> {
    let [b, c, ..] = call.shape;
    let n: usize = call.shape.iter().product();
    let spectral = needs == Needs::Spectrum;
    let fft_bytes = if spectral {
        plan::work_bytes_n(l, ordinal, &fft_dims(call.shape), b * c)?
    } else {
        0
    };
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    Ok(Layout {
        spec: take(if spectral { 8 * n } else { 0 }),
        tab: take(tab_bytes),
        tab_bytes,
        part: take(if spectral { 4 * b * c * RBLK } else { 0 }),
        fft: take(fft_bytes),
        fft_bytes,
        bytes: at,
    })
}

fn check(call: &Call) -> Result<()> {
    let s = call.shape;
    if s.contains(&0) || s.iter().any(|&d| u32::try_from(d).is_err()) {
        return Err(Error::Value(format!(
            "shape {s:?} must have every dimension in [1, 2^32)"
        )));
    }
    if call.items.len() != s[0] {
        return Err(Error::Value(format!(
            "{} item option sets for a batch of {}",
            call.items.len(),
            s[0]
        )));
    }
    crate::transforms::device::select_check::check(call.name, call.image, call.items)
}

/// The workspace bytes of `call` on device `ordinal`.
pub fn workspace(call: &Call, ordinal: i32) -> Result<Layout> {
    check(call)?;
    let (needs, _) = lookup(call.name)?;
    let l = Launch::new(&MODULE, ordinal, 0)?;
    layout(&l, ordinal, call, needs, ops::table_bytes(call)?)
}

/// Run `call` on the device batch `x` into `out` on `ordinal`'s `stream`.
pub fn apply(call: &Call, stream: (i32, u64), x: u64, out: u64, ws: (u64, usize)) -> Result<()> {
    apply_status(call, stream, (x, 0, out), ws, (0, (0, 0, 0)))
}

/// [`apply`] with an `int32 (B,)` status vector for a stage that checks its data (0: none; such
/// a stage then refuses), folded into the device record `record` (null: the caller folds).
/// `mask` is the batch's `<image>.mask` (bool / uint8 of `x`'s shape) for a masked mode, else 0.
pub fn apply_status(
    call: &Call,
    (ordinal, stream): (i32, u64),
    (x, mask, out): (u64, u64, u64),
    ws: (u64, usize),
    (status, record): (u64, status::Record),
) -> Result<()> {
    check(call)?;
    let (needs, run) = lookup(call.name)?;
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let lay = layout(&l, ordinal, call, needs, ops::table_bytes(call)?)?;
    common::buffers(&l, call, (x, out), (ws, lay.bytes), status)?;
    let c = Launch::new(&lanec::MODULE, ordinal, stream)?;
    let dev = Dev {
        c,
        l,
        ordinal,
        shape: call.shape,
        ws: ws.0,
        lay,
        status,
        mask,
    };
    let b = call.shape[0];
    if status != 0 {
        dev.l.zero(status, 4 * b)?; // whether a stage writes it can depend on its options
    }
    run(&dev, call, (x, out))?;
    status::fold(
        (ordinal, stream),
        (status, status::aux_of(status, b)),
        b,
        record,
    )
}

/// The workspace bytes of a call whose op needs no spectrum (no device query).
pub fn plain_bytes(call: &Call) -> Result<usize> {
    check(call)?;
    match lookup(call.name)? {
        (Needs::Plain, _) => Ok(ops::table_bytes(call)?.div_ceil(256) * 256),
        _ => Err(Error::Unsupported(format!(
            "{} needs a spectrum",
            call.name
        ))),
    }
}

/// Draws `start .. start + n` of stream `seed`'s float64 normal into the device buffer `out`.
pub fn normal64(
    ordinal: i32,
    stream: u64,
    seed: u64,
    start: u64,
    n: usize,
    out: u64,
) -> Result<()> {
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let blocks = u32::try_from(n.div_ceil(BLOCK as usize))
        .map_err(|_| Error::Unsupported(format!("{n} draws exceed one launch")))?;
    let mut a = [Arg::P(out), Arg::L(n as u64), Arg::L(seed), Arg::L(start)];
    l.run("tf_normal64", (blocks, 1), BLOCK, &mut a)
}

/// The launch context of one call.
pub(super) struct Dev {
    pub l: Launch,
    /// The launch of `lanec::MODULE` on the same stream.
    pub c: Launch,
    pub ordinal: i32,
    pub shape: [usize; 5],
    pub ws: u64,
    pub lay: Layout,
    /// The call's status vector (0 when the caller passed none).
    pub status: u64,
    /// The batch's `<image>.mask` (0 when the call has none).
    pub mask: u64,
}

impl Dev {
    pub fn at(&self, offset: usize) -> u64 {
        self.ws + offset as u64
    }

    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }

    /// `run` on `lanec::MODULE`.
    pub fn runc(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        let blocks = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{n} threads exceed one launch")))?;
        self.c.run(name, (blocks, 1), BLOCK, args)
    }

    pub fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        let blocks = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{n} threads exceed one launch")))?;
        self.l.run(name, (blocks, 1), BLOCK, args)
    }

    /// Upload `t` at byte `off` of the table region.
    pub fn table<T: Copy>(&self, off: usize, t: &[T]) -> Result<u64> {
        if off + std::mem::size_of_val(t) > self.lay.tab_bytes {
            return Err(Error::Value("a host table exceeds the table region".into()));
        }
        let at = self.at(self.lay.tab + off);
        self.l.upload(at, t)?;
        Ok(at)
    }

    /// The unnormalised DFT of every channel of the spectrum region, in place.
    pub fn fft(&self, inverse: bool) -> Result<()> {
        let [b, c, ..] = self.shape;
        let z = self.at(self.lay.spec);
        let work = (self.at(self.lay.fft), self.lay.fft_bytes);
        plan::fftn(
            &self.l,
            self.ordinal,
            &fft_dims(self.shape),
            b * c,
            (z, z),
            work,
            inverse,
        )
    }
}
