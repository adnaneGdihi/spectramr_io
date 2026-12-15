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

/// A plan's table and launch: `image` multiplies the image itself, else the k-space.
struct Ready(Vec<f32>, Mode, bool);

/// `plan`'s table, or the outcome of a plan that runs nothing.
fn ready(dev: &Dev, plan: KPlan) -> Result<std::result::Result<Ready, Outcome>> {
    let [b, _, h, w] = dev.shape;
    Ok(Ok(match plan {
        KPlan::Skip(Applied::Identity) => return Ok(Err(Outcome::Identity)),
        KPlan::Skip(_) => return Ok(Err(Outcome::Unchanged)),
        KPlan::Mul(m, _, Domain::UnlessOne) if m.all_one() => return Ok(Err(Outcome::Unchanged)),
        KPlan::Mul(m, per, dom) => {
            let (t, code, len) = match m {
                Factors::Real(v) => {
                    let n = v.len();
                    (v, 0, n)
                }
                Factors::Complex(v) => (v.iter().flat_map(|z| [z.re, z.im]).collect(), 1, v.len()),
            };
            let (pc, ps) = per_sample(dev.shape, len, per)?;
            Ready(t, Mode::of(code, pc, ps), dom == Domain::Image)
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
            Ready(t, Mode::of(code, 0, lines == b * h && b > 1), false)
        }
        KPlan::Bernoulli { thr, u, rows, cols } => {
            let Some((st, Kind::Uniform, _, off)) = u.counters() else {
                return Err(native_only());
            };
            let mut m = Mode::of(4, 1, false);
            m.seed = st.seed();
            m.off = off;
            m.block = [rows.start, rows.end, cols.start, cols.end];
            Ready(thr, m, false)
        }
    }))
}

/// Run `plan` on complex `(x, out)`: `fft`, the multiply, `ifft` (the multiply alone in the
/// image).
pub(crate) fn run(dev: &Dev, plan: KPlan, (x, out): (u64, u64)) -> Result<Outcome> {
    let Ready(t, m, image) = match ready(dev, plan)? {
        Ok(r) => r,
        Err(outcome) => return Ok(outcome),
    };
    let t = dev.table(&t)?;
    if image {
        launch(dev, (x, out), t, m, true)?;
        return Ok(Outcome::Computed);
    }
    let buf = dev.at(dev.lay.buf);
    dev.fft(x, buf, false)?;
    launch(dev, (buf, buf), t, m, false)?;
    dev.fft(buf, out, true)?;
    Ok(Outcome::Computed)
}

/// A k-space `plan` on the unnormalised FFT `y` in place, the pair's scale `1 / (H W)` folded in;
/// `false` when the plan multiplies nothing (`y` is then unscaled).
pub(super) fn on_fft(dev: &Dev, plan: KPlan, y: u64) -> Result<bool> {
    match ready(dev, plan)? {
        Ok(Ready(_, _, true)) => Err(Error::Value("an image-domain plan on k-space".into())),
        Ok(Ready(t, m, false)) => {
            let t = dev.table(&t)?;
            launch(dev, (y, y), t, m, false)?;
            Ok(true)
        }
        Err(_) => Ok(false),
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

use crate::degrade::{lines, motion, phase, receive, sequence, spokes, undersample as us};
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
    radial(spokes::Radial) = spokes::radial_plan,
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn u_refuses_rather_than_truncates() {
        assert!(matches!(u(7), Arg::U(7)));
        assert!(matches!(u(u32::MAX as usize + 2), Arg::Over(v) if v == u32::MAX as u64 + 2));
    }
}
