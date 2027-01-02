//! Factors on the `(slice or kz, ky)` lines, each line at its time in the geometry's order:
//!
//! - `flow_ghosts`: `x + F^-1(m F(V x))`, `m = θ max_depth cos(2π (t / T_card + φ0))` per sample
//!   and line, `V` the vessels of [`super::gains`]. Draw `rand`: eleven uniforms per sample.
//! - `b0_drift`: a drift `θ max_offset_hz τ`, `τ` the line's time over the last one; a spin-warp line
//!   moves along readout, an EPI shot (one per slice, or one per kz) along phase encode.
//! - `gradient_delay`: the 2-D kernel's readout ramp, alternating with ky, on every slice or
//!   partition; it does not depend on kz, so the 3-D call needs no transform along it.
//!
//! A factor that is constant along readout needs no readout transform either: the host leaves it
//! out. Equivalence: the 2-D kernels' (the FFT pair). Peak memory: in place, plus for a readout
//! drift one `D H W` complex table.

use super::super::super::super::core::error::Result;
use super::super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::super::super::super::kernels::fft::Dir;
use super::super::super::super::kernels::math::elementwise::add_alpha;
use super::super::super::draws::Kind;
use super::super::super::drift::{B0Drift, epi_shift, epi_spacing, readout_shift};
use super::super::super::flow::{FlowGhosts, ghost_lines, positive};
use super::super::super::kspace::{Mul, Per, centred_freqs, cis, ramp, scale};
use super::super::super::phase::{GradientDelay, delay_lines, delay_ramp};
use super::super::super::{C32, Ctx};
use super::super::inflow::{N_DRAWS, vessels};
use super::super::noise::{encoded_fft, encoded_fft_of};
use super::super::plan::{Vessels, VolPlan};
use super::super::timing::line_times;
use super::super::{Vol, VolRun};
use super::{ChemPlan, scale_rows, wrap};

const TWO_PI: f32 = 2.0 * std::f32::consts::PI;
const GHOSTS: &str = "flow_ghosts";

pub(crate) struct GhostPlan {
    pub vessels: Vessels,
    /// The factor of each `(sample, line)`, `[B, D, H]`.
    pub lines: Vec<f32>,
}

/// A readout shift's phase per pixel at each centred `kx`.
pub(crate) fn readout_rates(w: usize) -> Vec<f32> {
    centred_freqs(w).iter().map(|f| -TWO_PI * f).collect()
}

/// `b0_drift`: the shift (px) of each `(slice or kz, ky)` line.
pub(crate) struct DriftPlan {
    pub shift: Vec<f32>,
    /// Along readout (spin-warp), else along phase encode (EPI).
    pub readout: bool,
}

impl DriftPlan {
    /// An EPI shift's factor of each `(slice or kz, ky)` line.
    pub(crate) fn epi_factors(&self, h: usize) -> Vec<C32> {
        let fy = centred_freqs(h);
        let at = |(l, &d): (usize, &f32)| cis(-TWO_PI * (fy[l % h] * d));
        self.shift.iter().enumerate().map(at).collect()
    }
}

impl VolRun for FlowGhosts {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let tr = positive(GHOSTS, "tr_ms", &self.tr_ms)?;
        let tc = positive(GHOSTS, "t_card_ms", &self.t_card_ms)?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let [b, _, d, h, _] = v.shape;
        let u = v.ctx.draw("rand", Kind::Uniform, b, N_DRAWS)?;
        let vessels = vessels(GHOSTS, v, &u)?;
        let times: Vec<f64> = line_times(v.geom, d, h, tr * 1e-3)?
            .into_iter()
            .map(f64::from)
            .collect();
        let lines = ghost_lines(&times, tc, v.theta * self.max_depth, &u, b)?;
        wrap(ChemPlan::Ghosts(GhostPlan { vessels, lines }))
    }
}

pub(super) fn ghosts(p: &GhostPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    scale_rows(v, x, out, |[s, coil, k, j], g| {
        for (i, g) in g.iter_mut().enumerate() {
            *g = p.vessels.at([s, coil, k, j, i], v.shape);
        }
    })?;
    encoded_fft_of(None, out, v, Dir::Forward, false)?;
    let lines = Mul::Real(&p.lines);
    scale(out, [b, c, d * h, w], lines, Per::Line, v.threads)?;
    encoded_fft_of(None, out, v, Dir::Inverse, false)?;
    let threads = threads_for(size_of_val(out), v.threads);
    try_for_each_run(out, w, threads, |first, run| {
        run.iter_mut()
            .zip(&x[first * w..])
            .for_each(|(g, &z)| *g = add_alpha(z, *g));
        Ok(())
    })
}

/// Each line's time over the last one's, or for an EPI its slice's or partition's mean time over
/// the last mean.
fn taus(v: &Vol, epi: bool) -> Result<Vec<f64>> {
    let [_, _, d, h, _] = v.shape;
    let times = line_times(v.geom, d, h, 1.0)?;
    let mut t: Vec<f64> = times.into_iter().map(f64::from).collect();
    if epi {
        for shot in t.chunks_mut(h) {
            let mean = shot.iter().sum::<f64>() / h as f64;
            shot.fill(mean);
        }
    }
    let last = t.iter().fold(1e-30f64, |m, &v| m.max(v));
    Ok(t.into_iter().map(|v| v / last).collect())
}

impl VolRun for B0Drift {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let epi = epi_spacing(self)?;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let hz = v.theta * self.max_offset_hz;
        let shift = taus(v, epi.is_some())?
            .into_iter()
            .map(|t| match epi {
                Some(esp) => epi_shift(hz * t, v.shape[3], esp),
                None => readout_shift(hz * t, self),
            })
            .collect();
        wrap(ChemPlan::Drift(DriftPlan {
            shift,
            readout: epi.is_none(),
        }))
    }
}

pub(super) fn drift(p: &DriftPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let (shape, t) = ([b, c, d * h, w], v.threads);
    if p.readout {
        let fx = readout_rates(w);
        let m = ramp(d * h, w, |line, i| fx[i] * p.shift[line], t)?;
        encoded_fft_of(Some(x), out, v, Dir::Forward, true)?;
        scale(out, shape, Mul::Complex(&m), Per::Point, t)?;
        return encoded_fft(out, v, Dir::Inverse);
    }
    encoded_fft_of(Some(x), out, v, Dir::Forward, false)?;
    let m = p.epi_factors(h);
    scale(out, shape, Mul::Complex(&m), Per::Line, t)?;
    encoded_fft_of(None, out, v, Dir::Inverse, false)
}

impl VolRun for GradientDelay {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        Ok(delay_ramp(self, v.theta)?.map(|c| VolPlan::Chemistry(ChemPlan::Delay(c))))
    }
}

/// The 2-D kernel on `(B, C D, H, W)`.
pub(super) fn delay(ramp: f32, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let ctx = Ctx {
        shape: [b, c * d, h, w],
        ..*v.ctx
    };
    out.copy_from_slice(x);
    delay_lines(ramp, &ctx, out)
}
