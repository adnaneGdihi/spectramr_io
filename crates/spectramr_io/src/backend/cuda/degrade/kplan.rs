//! The device body of a [`KPlan`] (`kplan.cu`): the op's host plan is uploaded as one table
//! through pinned staging, and one pass of `kp_mul` runs between the forward and inverse FFT
//! (or on the image). The centring shifts cancel around a pointwise multiply, so there is no
//! permute pass, and both orthonormal scales fold into the multiply.

use crate::backend::cuda::degrade::{Dev, Outcome};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;
use crate::degrade::draws::Kind;
use crate::degrade::kplan::{C, Domain, Factors, KPlan, Phase};
use crate::degrade::kspace::{Per, centred_freqs};
use crate::degrade::op::{OpSpec, bind};
use crate::degrade::{Applied, Ctx};

fn u(v: usize) -> Arg {
    Arg::U(v as u32)
}

/// The factor source of one `kp_mul` launch.
struct Mode {
    code: usize,
    per: usize,
    ps: bool,
    seed: u64,
    off: u64,
    block: [usize; 4],
}

impl Mode {
    fn of(code: usize, per: usize, ps: bool) -> Self {
        Mode {
            code,
            per,
            ps,
            seed: 0,
            off: 0,
            block: [0; 4],
        }
    }
}

fn launch(dev: &Dev, (src, dst): (u64, u64), t: u64, m: Mode, image: bool) -> Result<()> {
    let [_, c, h, w] = dev.shape;
    let total = dev.elems();
    let s = (1.0 / (h * w) as f64) as f32;
    let [r0, r1, c0, c1] = m.block;
    let mut a = [
        Arg::P(src),
        Arg::P(dst),
        Arg::P(t),
        u(h),
        u(w),
        Arg::L(total as u64),
        u(m.per),
        Arg::U(m.ps.into()),
        u(c),
        u(m.code),
        Arg::U(image.into()),
        Arg::F(s),
        Arg::F(C),
        Arg::L(m.seed),
        Arg::L(m.off),
        u(r0),
        u(r1),
        u(c0),
        u(c1),
    ];
    dev.run("kp_mul", total, &mut a)
}

/// `fft`, the multiply, `ifft`; the multiply alone in the image.
fn apply(dev: &Dev, t: &[f32], m: Mode, image: bool, (x, out): (u64, u64)) -> Result<Outcome> {
    let t = dev.table(t)?;
    if image {
        launch(dev, (x, out), t, m, true)?;
        return Ok(Outcome::Written);
    }
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    launch(dev, (buf, buf), t, m, false)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Written)
}

/// Whether `len` factors of `per` are one table per sample (the host's `per_sample` check).
fn per_sample(shape: [usize; 4], len: usize, per: Per) -> Result<(usize, bool)> {
    let [b, _, h, w] = shape;
    let (code, n) = match per {
        Per::Line => (0, h),
        Per::Point => (1, h * w),
        Per::Column => (2, w),
    };
    if len != n && len != b * n {
        return Err(Error::Value(format!(
            "a multiplier of {len} values for {n} factors of {b} samples"
        )));
    }
    Ok((code, len == b * n && b > 1))
}

/// Run `plan` on complex `(x, out)`.
pub(crate) fn run(dev: &Dev, plan: KPlan, io: (u64, u64)) -> Result<Outcome> {
    let [b, _, h, w] = dev.shape;
    match plan {
        KPlan::Skip(Applied::Done) => Ok(Outcome::Unchanged),
        KPlan::Skip(Applied::Identity) => Ok(Outcome::Identity),
        KPlan::Mul(m, _, Domain::UnlessOne) if m.all_one() => Ok(Outcome::Unchanged),
        KPlan::Mul(m, per, dom) => {
            let (t, code, len) = match m {
                Factors::Real(v) => (v.clone(), 0, v.len()),
                Factors::Complex(v) => (v.iter().flat_map(|z| [z.re, z.im]).collect(), 1, v.len()),
            };
            let (pc, ps) = per_sample(dev.shape, len, per)?;
            apply(dev, &t, Mode::of(code, pc, ps), dom == Domain::Image, io)
        }
        KPlan::Ramp(p) => {
            let lines = p.lines();
            if lines != h && lines != b * h {
                return Err(Error::Value(format!(
                    "a ramp of {lines} lines for {b} x {h}"
                )));
            }
            let (t, code) = match p {
                Phase::Shift(d) => (centred_freqs(w).into_iter().chain(d).collect(), 2),
                Phase::PeRo(pe, ro) if pe.len() == b * h => {
                    let mut t = centred_freqs(h);
                    t.extend(centred_freqs(w));
                    t.extend(pe);
                    t.extend(ro);
                    (t, 3)
                }
                Phase::PeRo(..) => {
                    return Err(Error::Value(
                        "a pe/ro ramp takes one line per sample".into(),
                    ));
                }
            };
            apply(
                dev,
                &t,
                Mode::of(code, 0, lines == b * h && b > 1),
                false,
                io,
            )
        }
        KPlan::Bernoulli { thr, u, rows, cols } => {
            let Some((st, Kind::Uniform, _, off)) = u.counters() else {
                return Err(native_only());
            };
            let mut m = Mode::of(4, 1, false);
            m.seed = st.seed();
            m.off = off;
            m.block = [rows.start, rows.end, cols.start, cols.end];
            apply(dev, &thr, m, false, io)
        }
    }
}

pub(super) fn native_only() -> Error {
    Error::Unsupported("the CUDA stage draws natively; injected draws are degrade_into's".into())
}

type Opts<'a> = &'a [(String, Meta)];

/// Plan ops: bind the options, take the host plan, run it.
macro_rules! plans {
    ($( $f:ident($t:ty) = $plan:path ),* $(,)?) => {$(
        pub(super) fn $f(dev: &Dev, ctx: &Ctx, opts: Opts, io: (u64, u64)) -> Result<Outcome> {
            let o = bind(&<$t>::SPEC, opts, <$t>::read)?;
            run(dev, $plan(&o, ctx)?, io)
        }
    )*};
}

use crate::degrade::{lines, motion, phase, receive, sequence, undersample as us};
plans!(
    cartesian(us::Cartesian) = us::cartesian_plan,
    vd_undersamp(us::Vd2d) = us::vd_2d_plan,
    vd_cartesian(us::VdCartesian) = us::vd_cartesian_plan,
    kspace_undersample(us::CoreUndersample) = us::core_plan,
    partial_fourier(lines::PartialFourier) = lines::partial_fourier_plan,
    nyquist_ghost(lines::NyquistGhost) = lines::nyquist_ghost_plan,
    stimulated_echo(phase::StimulatedEcho) = phase::stimulated_echo_plan,
    random_motion(motion::Random) = motion::random_plan,
    translation_drift(motion::TranslationDrift) = motion::translation_drift_plan,
    sudden_motion(motion::Sudden) = motion::sudden_plan,
    core_motion(motion::CoreMotion) = motion::core_plan,
    vibration(motion::Vibration) = motion::vibration_plan,
    gain_drift(receive::GainDrift) = receive::gain_drift_plan,
    tse_t2_blur(sequence::TseT2Blur) = sequence::tse_t2_blur_plan,
    t1_shot_blur(sequence::T1ShotBlur) = sequence::t1_shot_blur_plan,
);
