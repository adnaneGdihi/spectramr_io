//! The degradations on whole batches already on a CUDA device (`--features cuda`): torch owns
//! the input, the output, a workspace tensor and the stream; this enqueues NVRTC kernels and
//! cuFFT transforms on that stream and never synchronises, allocates or copies to the host.
//!
//! A call runs every check of [`crate::degrade::apply`] (the shared `context`), binds the op's options
//! through its own `Spec` (the one option reader), takes the op's host-side plan (draw tables,
//! factors; the same function the host kernel calls) and uploads it into the workspace, then runs
//! the op's device body. Random fields the host plan does not tabulate are generated on the
//! device from the call's stream at the host's counters, bitwise (`kernels.cu`, `normal_f32`).
//! Injected (parity) draws are refused: they are `degrade_into`'s. Values match the host path to
//! the FFT's rounding (cuFFT against rustfft) and libm against CUDA's `sincosf`/`hypotf`.
//!
//! Input `(B, C, H, W)` complex64 or float32, `out` of the same shape and dtype, not
//! overlapping it; a real input is lifted to complex and the result returned as `|y|`, as the
//! host's `domain` does. Workspace: [`Layout`].

mod cs;
mod dev;
mod fold;
mod kart;
mod kline;
mod knoise;
mod kplan;
mod kpose;
mod krf;
mod levels;
mod noise;
mod offres;
mod ops;
mod phys;
mod twin;

pub(super) use dev::Dev;
use dev::{abs, lift};

use crate::backend::cuda::runtime::plan;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::{Call, Ctx, Draws, Inputs, Source, context};

static MODULE: Module = Module {
    name: "degrade.cu",
    source: concat!(
        include_str!("../runtime/rng.cu"),
        include_str!("../runtime/select.cu"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/warp.cu"),
        include_str!("kernels.cu"),
        include_str!("offres.cu"),
        include_str!("cs.cu"),
        include_str!("kplan.cu"),
        include_str!("noise.cu"),
        include_str!("kart.cu"),
        include_str!("kpose.cu"),
        include_str!("fold.cu")
    ),
    kernels: &[
        "st_lift",
        "st_abs",
        "st_window",
        "st_rigid_cols",
        "st_rigid_gather",
        "st_draws",
        "st_sumsq",
        "st_sigma",
        "st_corr_noise",
        "st_add_shifted",
        "of_field",
        "of_impulse",
        "of_pad",
        "of_accum",
        "of_spread",
        "of_crop_add",
        "cs_keys",
        "q_init",
        "q_hist",
        "q_pick",
        "q_level",
        "cs_pad",
        "cs_mask",
        "cs_scale",
        "cs_dc",
        "cs_tile_l1",
        "cs_tile_l2",
        "cs_tile_l3",
        "cs_tile_l4",
        "cs_crop",
        "kp_mul",
        "ns_sum",
        "ns_mean",
        "ns_core_sigma",
        "ns_cg_sigma",
        "ns_add",
        "ka_peak",
        "ka_peak_fin",
        "ka_parts",
        "ka_spike_hits",
        "ka_spike_add",
        "ka_keep_if_none",
        "ka_tone_w",
        "ka_tone_add",
        "ka_iq_mirror",
        "ka_iq_centre",
        "ka_dropout",
        "ka_select",
        "ka_knoise",
        "ka_res_sigma",
        "pz_render",
        "pz_gather",
        "ka_burst",
        "ka_transpose",
        "ka_gdelay",
        "fd_prof",
        "fd_sup",
        "fd_pad",
        "fd_gain",
        "fd_crop",
    ],
};

/// Partial sums per sample of `st_sumsq` (its `RBLK`).
pub(super) const RBLK: usize = 256;
pub(super) const BLOCK: u32 = 256;

/// Where a device op left its answer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Outcome {
    /// In the complex output.
    Written,
    /// The complexified input is the answer (a host kernel's `Done` without a change).
    Unchanged,
    /// `x` itself, unlifted (the host's `Applied::Identity`).
    Identity,
}

/// An op's device body on complex `(x, out)`.
pub(super) type Run = fn(&Dev, &Ctx, &[(String, Meta)], (u64, u64)) -> Result<Outcome>;
/// A core op's device body on `(x, out)` in the input's own dtype (`real`: float32).
type Native = fn(&Dev, &Ctx, &[(String, Meta)], bool, (u64, u64)) -> Result<()>;

/// The twin's chain: the call's axis and chain stages.
type Chain = fn(&Dev, &Ctx, &[&str], &[(String, Meta)], (u64, u64)) -> Result<Outcome>;

#[derive(Clone, Copy)]
enum Body {
    Complex(Run),
    Native(Native),
    Phys(phys::Run),
    Twin(Chain),
}
/// The workspace bytes an op needs past the shared [`Layout`] (its `extra` region).
pub(super) type Extra = fn(&Call, &[(String, Meta)], &Launch, i32) -> Result<usize>;

fn no_extra(_: &Call, _: &[(String, Meta)], _: &Launch, _: i32) -> Result<usize> {
    Ok(0)
}

/// The registry ops the device stage runs.
const OPS: [(&str, Run, Extra); 37] = [
    ("rigid_motion", ops::rigid, ops::rigid_extra),
    ("correlated_coil_noise", ops::corr, no_extra),
    ("gibbs", ops::gibbs, no_extra),
    ("recon_apodization", ops::apodization, no_extra),
    ("zero_fill_interp", ops::zero_fill, no_extra),
    ("t2star_blur", ops::t2star, no_extra),
    ("slice_pve", ops::slice_pve, no_extra),
    ("offres_blur_noncartesian", offres::run, offres::extra),
    ("cs_recon_artifacts", cs::run, cs::extra),
    ("cartesian_undersamp", kplan::cartesian, no_extra),
    ("vd_undersamp", kplan::vd_undersamp, no_extra),
    ("vd_cartesian", kplan::vd_cartesian, no_extra),
    ("partial_fourier", kplan::partial_fourier, no_extra),
    ("nyquist_ghost", kplan::nyquist_ghost, no_extra),
    ("stimulated_echo", kplan::stimulated_echo, no_extra),
    ("random_motion", kplan::random_motion, no_extra),
    ("translation_drift", kplan::translation_drift, no_extra),
    ("sudden_motion", kplan::sudden_motion, no_extra),
    ("mechanical_vibration", kplan::vibration, no_extra),
    ("receiver_gain_drift", kplan::gain_drift, no_extra),
    ("tse_t2_blur", kplan::tse_t2_blur, no_extra),
    ("t1_shot_blur", kplan::t1_shot_blur, no_extra),
    ("complex_gaussian", noise::complex_gaussian, no_extra),
    ("adc_clipping", kart::clipping, no_extra),
    ("adc_quantization", kart::quantization, no_extra),
    ("spike", krf::spike, krf::spike_extra),
    ("emi", krf::emi, krf::emi_extra),
    ("iq_ghost", kart::iq_ghost, no_extra),
    ("coil_dropout", kart::dropout, no_extra),
    ("antialias_rolloff", knoise::antialias, no_extra),
    ("resolution_snr", knoise::resolution, no_extra),
    ("pulsatile_motion", kpose::pulsatile, kpose::extra),
    ("respiratory_motion", kpose::respiratory, kpose::extra),
    (
        "local_intermittent_motion",
        kpose::local_intermittent,
        kpose::extra,
    ),
    ("radial_undersamp", kplan::radial, no_extra),
    ("emi_burst", kline::emi_burst, no_extra),
    ("gradient_delay", kline::gradient_delay, kline::gdelay_extra),
];

/// The core-library ops the device stage runs.
const CORE_OPS: [(&str, Run, Extra); 2] = [
    ("kspace_undersample", kplan::kspace_undersample, no_extra),
    ("motion", kplan::core_motion, no_extra),
];

/// The core-library ops that run in the input's dtype (`domain::run_core`).
const CORE_NATIVE: [(&str, Native, Extra); 2] = [
    ("gaussian_noise", noise::gaussian_noise, noise::core_extra),
    ("rician_noise", noise::rician_noise, noise::core_extra),
];

/// The registry ops that run in the input's dtype (`domain::run_core`).
const REG_NATIVE: [(&str, Native, Extra); 1] = [("fov_foldover", fold::run, fold::extra)];

fn native(source: Source) -> &'static [(&'static str, Native, Extra)] {
    match source {
        Source::Core => &CORE_NATIVE,
        Source::Registry => &REG_NATIVE,
        _ => &[],
    }
}

/// The physics-field ops, run in the input's own domain (`phys`).
fn phys_ops(source: Source) -> &'static [(&'static str, phys::Run, Extra)] {
    match source {
        Source::Registry => phys::OPS,
        _ => &[],
    }
}

/// The physics-field ops on the lifted complex batch (`phys::LIFTED`: k-space plans).
fn lifted(source: Source) -> &'static [(&'static str, Run, Extra)] {
    match source {
        Source::Registry => phys::LIFTED,
        _ => &[],
    }
}

fn table(source: Source) -> &'static [(&'static str, Run, Extra)] {
    match source {
        Source::Registry => &OPS,
        Source::Core => &CORE_OPS,
        Source::Twin => &[],
    }
}

/// The `(source, axis)` names the device stage runs.
pub fn names() -> Vec<(&'static str, &'static str)> {
    [Source::Registry, Source::Core, Source::Twin]
        .into_iter()
        .flat_map(|s| {
            let a = table(s)
                .iter()
                .chain(lifted(s))
                .map(move |(n, _, _)| (s.label(), *n));
            let b = native(s).iter().map(move |(n, _, _)| (s.label(), *n));
            let p = phys_ops(s).iter().map(move |(n, _, _)| (s.label(), *n));
            a.chain(b).chain(p)
        })
        .chain(twin::names().map(|n| (Source::Twin.label(), n)))
        .collect()
}

fn lookup(source: Source, name: &str) -> Result<(Body, Extra)> {
    crate::degrade::check_name(source, name)?;
    if source == Source::Twin && twin::names().any(|n| n == name) {
        return Ok((Body::Twin(twin::chain), twin::extra));
    }
    if let Some((_, f, e)) = lifted(source).iter().find(|(n, _, _)| *n == name) {
        return Ok((Body::Complex(*f), *e));
    }
    if let Some((_, f, e)) = phys_ops(source).iter().find(|(n, _, _)| *n == name) {
        return Ok((Body::Phys(*f), *e));
    }
    resolve(source, name, table(source), native(source))
}

/// The device body of a host-known `name` in these tables, or the refusal of one without.
fn resolve(
    source: Source,
    name: &str,
    complex: &[(&str, Run, Extra)],
    core: &[(&str, Native, Extra)],
) -> Result<(Body, Extra)> {
    let complex = complex.iter().find(|(n, _, _)| *n == name);
    let core = core.iter().find(|(n, _, _)| *n == name);
    match (complex, core) {
        (Some((_, f, e)), _) => Ok((Body::Complex(*f), *e)),
        (None, Some((_, f, e))) => Ok((Body::Native(*f), *e)),
        (None, None) => Err(Error::Unsupported(format!(
            "{}/{name} has no CUDA stage yet; the device stage runs {:?} \
             (degrade_into runs every op on the host)",
            source.label(),
            names()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A host op absent from the device tables is refused by name, never run on the host; the
    // tables are passed in, so the check does not depend on which real ops still lack a body.
    #[test]
    fn a_host_op_without_a_device_body_is_refused() {
        crate::degrade::check_name(Source::Registry, "gibbs").unwrap();
        let err = resolve(Source::Registry, "gibbs", &[], &[]).err().unwrap();
        assert!(matches!(&err, Error::Unsupported(m) if m.contains("gibbs has no CUDA stage")));
    }
}

/// Byte offsets into the caller's workspace, each 256-byte aligned: the complex scratch `buf`
/// (`B C H W`), the lifted input and complex output of a real call, the host tables, the
/// reduction partials, the cuFFT work area and the op's own region (`extra`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub buf: usize,
    pub lift: usize,
    pub lift_out: usize,
    pub tab: usize,
    pub tab_bytes: usize,
    pub part: usize,
    pub sigma: usize,
    pub fft: usize,
    pub fft_bytes: usize,
    pub extra: usize,
    pub extra_bytes: usize,
    pub bytes: usize,
}

fn layout(
    l: &Launch,
    ordinal: i32,
    shape: [usize; 4],
    real: bool,
    extra_bytes: usize,
) -> Result<Layout> {
    let [b, c, h, w] = shape;
    let n = b * c * h * w;
    let tab_bytes = 4 * (h * w + 4 * (h + w) + b * (2 * h + 32) + 2 * c * c + 64);
    let fft_bytes = plan::work_bytes(l, ordinal, h, w, b * c)?;
    let mut at = 0usize;
    let mut take = |bytes: usize| {
        let o = at;
        at += bytes.div_ceil(256) * 256;
        o
    };
    let complex = 8 * n;
    Ok(Layout {
        buf: take(complex),
        lift: take(if real { complex } else { 0 }),
        lift_out: take(if real { complex } else { 0 }),
        tab: take(tab_bytes),
        tab_bytes,
        part: take(8 * b * RBLK),
        sigma: take(4 * b),
        fft: take(fft_bytes),
        fft_bytes,
        extra: take(extra_bytes),
        extra_bytes,
        bytes: at,
    })
}

/// Whether a real input is lifted to complex for the body (the native and field bodies run in
/// the input's own dtype).
fn lifts(real: bool, body: Body) -> bool {
    real && matches!(body, Body::Complex(_) | Body::Twin(_))
}

/// The workspace bytes of `call` with `opts` on `real` (float32) input on device `ordinal`.
pub fn workspace(call: &Call, real: bool, ordinal: i32, opts: &[(String, Meta)]) -> Result<Layout> {
    let (body, extra) = lookup(call.source, call.name)?;
    let l = Launch::new(&MODULE, ordinal, 0)?;
    let e = extra(call, opts, &l, ordinal)?;
    layout(&l, ordinal, call.shape, lifts(real, body), e)
}

fn check_shape(shape: [usize; 4]) -> Result<()> {
    if shape.contains(&0) || shape.iter().any(|&d| u32::try_from(d).is_err()) {
        return Err(Error::Value(format!(
            "shape {shape:?} must have every dimension in [1, 2^32)"
        )));
    }
    Ok(())
}

/// The device pointers of one call: input, output and the workspace `(pointer, bytes)`.
pub struct Buffers {
    pub x: u64,
    pub out: u64,
    pub workspace: (u64, usize),
}

/// Degrade the device batch `x` into `out` on `ordinal`'s `stream`, as [`crate::degrade::apply`] would.
pub fn apply(
    call: &Call,
    real: bool,
    (ordinal, stream): (i32, u64),
    buffers: Buffers,
    opts: &[(String, Meta)],
    inputs: &Inputs,
) -> Result<()> {
    let (body, extra) = lookup(call.source, call.name)?;
    check_shape(call.shape)?;
    let draws = Draws::default();
    let (_, ctx) = context(call, opts, &draws, inputs)?;
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let e = extra(call, opts, &l, ordinal)?;
    let lay = layout(&l, ordinal, call.shape, lifts(real, body), e)?;
    if buffers.workspace.1 < lay.bytes {
        return Err(Error::Value(format!(
            "workspace of {} bytes, the call needs {}",
            buffers.workspace.1, lay.bytes
        )));
    }
    let dev = Dev {
        l,
        ordinal,
        shape: call.shape,
        ws: buffers.workspace.0,
        lay,
    };
    let n = dev.elems();
    match body {
        Body::Native(f) => return f(&dev, &ctx, opts, real, (buffers.x, buffers.out)),
        Body::Phys(f) => {
            let io = phys::Io {
                x: buffers.x,
                out: buffers.out,
                real,
            };
            if f(&dev, &ctx, opts, io)? == Outcome::Identity {
                dev.l
                    .copy(buffers.out, buffers.x, n * if real { 4 } else { 8 })?;
            }
            return Ok(());
        }
        Body::Complex(_) | Body::Twin(_) => {}
    }
    let (xc, oc) = if real {
        let (a, b) = (dev.at(lay.lift), dev.at(lay.lift_out));
        lift(&dev, buffers.x, a)?;
        (a, b)
    } else {
        (buffers.x, buffers.out)
    };
    let outcome = match body {
        Body::Complex(f) => f(&dev, &ctx, opts, (xc, oc))?,
        Body::Twin(f) => {
            let stages: Vec<&str> = std::iter::once(call.name)
                .chain(call.chain.iter().copied())
                .collect();
            f(&dev, &ctx, &stages, opts, (xc, oc))?
        }
        Body::Native(_) | Body::Phys(_) => {
            return Err(Error::Value(
                "a native or field body has no complex outcome".into(),
            ));
        }
    };
    let bytes = n * if real { 4 } else { 8 };
    match (outcome, real) {
        (Outcome::Identity, _) => dev.l.copy(buffers.out, buffers.x, bytes)?,
        (Outcome::Unchanged, false) => dev.l.copy(buffers.out, buffers.x, bytes)?,
        (Outcome::Unchanged, true) => abs(&dev, xc, buffers.out)?,
        (Outcome::Written, true) => abs(&dev, oc, buffers.out)?,
        (Outcome::Written, false) => {}
    }
    Ok(())
}

/// `n` values of the call stream `seed`'s float32 normal (else uniform) from `start` into the
/// device buffer `out`: the device generator, for tests against `rng::Stream`.
pub fn draws(
    ordinal: i32,
    stream: u64,
    seed: u64,
    start: u64,
    n: usize,
    normal: bool,
    out: u64,
) -> Result<()> {
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let mut a = [
        Arg::P(out),
        Arg::L(n as u64),
        Arg::L(seed),
        Arg::L(start),
        Arg::U(normal.into()),
    ];
    l.run("st_draws", Dev::grid(n)?, BLOCK, &mut a)
}

/// The call seed's stream key of `(source, axis)` under `master_seed` (what [`draws`] takes).
pub fn stream_seed(source: Source, name: &str, master_seed: i128) -> Result<u64> {
    crate::degrade::axis_seed(source, name, master_seed)
}
