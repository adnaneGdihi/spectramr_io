//! `spin_history` (`catalogue/multislice_history.py`, D62): through-plane motion carries
//! magnetisation history between slices. One rigid through-plane shift per shot (8 shots of
//! consecutive acquisition time, peak `5 mm theta`); a spin that hops from slice `j` to `k` was
//! last excited `dt'` before its first excitation in `k`, so its signal gain over a static spin is
//! `1 + a q^n` with `a = M_0 / M_ss - 1`, `M_0 = 1 - (1 - M_ss cos a) exp(-dt' / T1)`,
//! `q = E1 cos a`, `n` the excitations of its slice since the hop. Multislice weights each of the
//! two neighbouring source slices by its own `a`; 3-D only the voxels sourced outside the slab
//! (inflow, `M_0 = 1`). k-space lines come from the shot they were acquired in; the result is
//! `ifft(k_a + q^n k_b)`. Draw `rand`: one uniform per shot and sample. Equivalence: float32 as
//! the owner's, the hop intervals and gains in float64, FFT rounding per state.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::{Conv, Dir, transform_inplace};
use super::super::C32;
use super::super::draws::Kind;
use super::geometry::Mode;
use super::history_steps::{Hop, excess_gain, lines_since_hop, reach, shot_times, steady_state};
use super::plan::{HistoryPlan, VolPlan};
use super::profile::{intervals_at, positive, slab_coverage};
use super::timing::{line_times, shot_index};
use super::warp::warp_dz;
use super::{Vol, VolRun};

pub(super) const NAME: &str = "spin_history";
const N_SHOTS: usize = 8;
const MOTION_TR_S: f64 = 0.5;

pub(crate) struct SpinHistory {
    pub fa_deg: (f64, String),
    pub tr_ms: (f64, String),
    pub t1_ms: (f64, String),
    pub peak_dz_mm: f64,
}

/// One state of the multislice stack for sample `bi`: each slice the two source slices of the
/// hop `dz`, weighted by `hop`'s gains and the fractional part.
fn render_multislice(x: &[C32], dz: f32, hop: &Hop, v: &Vol, bi: usize, out: &mut [C32]) {
    let [_, c, d, h, w] = v.shape;
    let plane = h * w;
    let m0 = dz.floor();
    let f = dz - m0;
    let m0 = m0 as i64;
    for ci in 0..c {
        let base = (bi * c + ci) * d * plane;
        for k in 0..d {
            let (oa, ob) = (-m0, -m0 - 1);
            let (ga, gb) = (hop.gain(oa, k), hop.gain(ob, k));
            let sa = (k as i64 + oa).clamp(0, d as i64 - 1) as usize;
            let sb = (k as i64 + ob).clamp(0, d as i64 - 1) as usize;
            for i in 0..plane {
                let (za, zb) = (x[base + sa * plane + i], x[base + sb * plane + i]);
                out[base + k * plane + i] = (za * ga) * (1.0 - f) + (zb * gb) * f;
            }
        }
    }
}

/// One state of the 3-D volume: the rigid shift `-dz[b]` along D, then (`inflow`) the inflow gain
/// of the voxels sourced outside the slab.
fn render_volume(
    x: &[C32],
    dz: &[f32],
    inflow: Option<f32>,
    v: &Vol,
    out: &mut [C32],
) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let vol = d * h * w;
    let mut disp = vec![0f32; b * vol];
    for bi in 0..b {
        disp[bi * vol..(bi + 1) * vol].fill(-dz[bi]);
    }
    warp_dz(x, &disp, v.shape, v.threads, out)?;
    let Some(ex) = inflow else {
        return Ok(());
    };
    for (bi, &dzb) in dz.iter().enumerate().take(b) {
        for k in 0..d {
            let g = ex * (1.0 - slab_coverage(dzb, k, d));
            for ci in 0..c {
                let r = ((bi * c + ci) * d + k) * h * w..((bi * c + ci) * d + k + 1) * h * w;
                out[r].iter_mut().for_each(|z| *z *= g);
            }
        }
    }
    Ok(())
}

/// k-space whose line `(d, h)` comes from state `shots[d, h]`, each state rendered by `render`
/// and transformed over `axes` of `[B C, D, H, W]`.
fn assemble(
    v: &Vol,
    shots: &[usize],
    n_shots: usize,
    axes: &[usize],
    mut render: impl FnMut(usize, &mut [C32]) -> Result<()>,
) -> Result<Vec<C32>> {
    let [b, c, d, h, w] = v.shape;
    let n = b * c * d * h * w;
    let (mut acc, mut tmp) = (vec![C32::new(0.0, 0.0); n], vec![C32::new(0.0, 0.0); n]);
    for p in 0..n_shots {
        render(p, &mut tmp)?;
        transform_inplace(
            &mut tmp,
            &[b * c, d, h, w],
            axes,
            Dir::Forward,
            Conv::Centred,
        )?;
        for bc in 0..b * c {
            for line in (0..d * h).filter(|&l| shots[l] == p) {
                let r = (bc * d * h + line) * w..(bc * d * h + line + 1) * w;
                acc[r.clone()].copy_from_slice(&tmp[r]);
            }
        }
    }
    Ok(acc)
}

impl VolRun for SpinHistory {
    fn plan(&self, v: &Vol) -> Result<Option<VolPlan>> {
        let [b, _, d, h, _] = v.shape;
        let fa = positive(NAME, "fa_deg", self.fa_deg.0, &self.fa_deg.1)?;
        if fa > 180.0 {
            return Err(Error::Value(format!(
                "{NAME}: fa_deg must be in (0, 180], got {}",
                self.fa_deg.1
            )));
        }
        let tr_s = positive(NAME, "tr_ms", self.tr_ms.0, &self.tr_ms.1)? / 1000.0;
        let t1_s = positive(NAME, "t1_ms", self.t1_ms.0, &self.t1_ms.1)? / 1000.0;
        if v.theta <= 0.0 {
            return Ok(None);
        }
        let pitch = v.geom.voxel_mm.map_or(1.0, |m| m[0]);
        let shots = shot_index(&line_times(v.geom, d, h, MOTION_TR_S)?, N_SHOTS.min(d * h))?;
        let n_shots = shots.iter().max().map_or(0, |m| m + 1);
        let u = v.ctx.draw("rand", Kind::Uniform, b, n_shots)?;
        let span = (self.peak_dz_mm * v.theta / pitch) as f32;
        let mut dz = vec![0f32; b * n_shots];
        for bi in 0..b {
            let s = u.sample(bi)?;
            (0..n_shots).for_each(|p| dz[bi * n_shots + p] = (2.0 * s[p] - 1.0) * span);
        }
        let multislice = v.geom.mode == Mode::Multislice2d;
        let times: Vec<f64> = line_times(v.geom, d, h, tr_s)?
            .into_iter()
            .map(f64::from)
            .collect();
        let n_line = lines_since_hop(&times, &shots, (d, h), multislice);
        let (_, q) = steady_state(tr_s, t1_s, fa.to_radians());
        let qn: Vec<f32> = n_line.iter().map(|&n| q.powf(n as f64) as f32).collect();
        let mut plan = HistoryPlan {
            multislice,
            shots,
            n_shots,
            dz,
            qn,
            max_hop: 0,
            tables: Vec::new(),
            inflow: 0.0,
        };
        if !multislice {
            plan.inflow = excess_gain(f64::INFINITY, tr_s, t1_s, fa) as f32;
            return Ok(Some(VolPlan::History(plan)));
        }
        let max_hop = (self.peak_dz_mm / pitch).ceil() as i64 + 1;
        let offsets: Vec<i64> = (-max_hop..=max_hop).collect();
        let (first, start) = shot_times(&times, &plan.shots, (d, h), n_shots);
        let dt = intervals_at(
            v.geom,
            (d, h),
            tr_s,
            &offsets,
            &first,
            n_shots,
            Some(&start),
        )?;
        let nd = offsets.len() * d;
        plan.tables = (0..n_shots)
            .flat_map(|p| {
                let dt = &dt;
                (0..nd).map(move |i| {
                    if i / d == max_hop as usize {
                        0.0
                    } else {
                        excess_gain(dt[i * n_shots + p], tr_s, t1_s, fa) as f32
                    }
                })
            })
            .collect();
        plan.max_hop = max_hop;
        // Both source slices of every hop lie inside the table's reach, as `Hop::gain` checks.
        for p in 0..n_shots {
            for bi in 0..b {
                let m0 = plan.dz[bi * n_shots + p].floor() as i64;
                reach(-m0, max_hop)?;
                reach(-m0 - 1, max_hop)?;
            }
        }
        Ok(Some(VolPlan::History(plan)))
    }
}

pub(super) fn run_host(p: &HistoryPlan, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    let [b, c, d, h, w] = v.shape;
    let n_shots = p.n_shots;
    let dz_of = |s: usize| {
        (0..b)
            .map(|bi| p.dz[bi * n_shots + s])
            .collect::<Vec<f32>>()
    };
    let (k_a, k_b, axes): (Vec<C32>, Vec<C32>, &[usize]) = if p.multislice {
        let nd = (2 * p.max_hop as usize + 1) * d;
        let ones = vec![1f32; nd];
        // `stride` 0 reads the same table (the ones) for every shot.
        let run = |tables: &[f32], stride: usize| {
            assemble(v, &p.shots, n_shots, &[2, 3], |s, tmp| {
                let hop = Hop {
                    table: &tables[s * stride..s * stride + nd],
                    max_hop: p.max_hop,
                    d,
                };
                for (bi, z) in dz_of(s).iter().enumerate() {
                    render_multislice(x, *z, &hop, v, bi, tmp);
                }
                Ok(())
            })
        };
        (run(&ones, 0)?, run(&p.tables, nd)?, &[2, 3])
    } else {
        let run = |ex: Option<f32>| {
            assemble(v, &p.shots, n_shots, &[1, 2, 3], |s, tmp| {
                render_volume(x, &dz_of(s), ex, v, tmp)
            })
        };
        (run(None)?, run(Some(p.inflow))?, &[1, 2, 3])
    };
    let lines = d * h;
    for (i, ((o, a), bk)) in out.iter_mut().zip(&k_a).zip(&k_b).enumerate() {
        *o = *a + *bk * p.qn[(i / w) % lines];
    }
    transform_inplace(out, &[b * c, d, h, w], axes, Dir::Inverse, Conv::Centred)
}
