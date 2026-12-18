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
use super::profile::{intervals_at, positive, slab_coverage};
use super::timing::{line_times, shot_index};
use super::warp::warp_dz;
use super::{Vol, VolRun};

pub(super) const NAME: &str = "spin_history";
const N_SHOTS: usize = 8;
const MOTION_TR_S: f64 = 0.5;

pub(super) struct SpinHistory {
    pub fa_deg: (f64, String),
    pub tr_ms: (f64, String),
    pub t1_ms: (f64, String),
    pub peak_dz_mm: f64,
}

/// `(M_ss, q)`: the pre-excitation steady state and the per-excitation decay `E1 cos a`.
fn steady_state(tr_s: f64, t1_s: f64, alpha: f64) -> (f64, f64) {
    let e1 = (-tr_s / t1_s).exp();
    ((1.0 - e1) / (1.0 - e1 * alpha.cos()), e1 * alpha.cos())
}

/// `excess_gain`: `M_0 / M_ss - 1` of a hop with interval `dt` (`inf` allowed).
fn excess_gain(dt: f64, tr_s: f64, t1_s: f64, fa_deg: f64) -> f64 {
    let alpha = fa_deg.to_radians();
    let (m_ss, _) = steady_state(tr_s, t1_s, alpha);
    (1.0 - (1.0 - m_ss * alpha.cos()) * (-dt / t1_s).exp()) / m_ss - 1.0
}

/// `lines_since_hop`: excitations of each `[D, H]` line's spins since its shot began.
fn lines_since_hop(
    times: &[f64],
    shots: &[usize],
    (d, h): (usize, usize),
    per_slice: bool,
) -> Vec<usize> {
    if per_slice {
        let mut n = vec![0; d * h];
        for k in 0..d {
            for j in 0..h {
                n[k * h + j] = (0..h)
                    .filter(|&i| {
                        shots[k * h + i] == shots[k * h + j] && times[k * h + i] < times[k * h + j]
                    })
                    .count();
            }
        }
        return n;
    }
    let mut by_time: Vec<usize> = (0..d * h).collect();
    by_time.sort_by(|&a, &b| times[a].total_cmp(&times[b]));
    let mut order = vec![0usize; d * h];
    by_time.iter().enumerate().for_each(|(r, &i)| order[i] = r);
    let mut start = vec![d * h; shots.iter().max().map_or(0, |m| m + 1)];
    (0..d * h).for_each(|i| start[shots[i]] = start[shots[i]].min(order[i]));
    (0..d * h).map(|i| order[i] - start[shots[i]]).collect()
}

/// `shot_times`: each slice's first line time per shot `[D, S]` (0 where it has none) and each
/// shot's first line time `[S]`.
fn shot_times(
    times: &[f64],
    shots: &[usize],
    (d, h): (usize, usize),
    s: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut first = vec![f64::INFINITY; d * s];
    for k in 0..d {
        for j in 0..h {
            let c = &mut first[k * s + shots[k * h + j]];
            *c = c.min(times[k * h + j]);
        }
    }
    let start = (0..s)
        .map(|p| {
            (0..d)
                .map(|k| first[k * s + p])
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    first
        .iter_mut()
        .filter(|v| v.is_infinite())
        .for_each(|v| *v = 0.0);
    (first, start)
}

/// The two source slices of a hop `dz` voxels, weighted by `table[o + max_hop, k]`.
struct Hop<'a> {
    table: &'a [f32],
    max_hop: i64,
    d: usize,
}

impl Hop<'_> {
    fn gain(&self, o: i64, k: usize) -> Result<f32> {
        let oi = o + self.max_hop;
        if !(0..=2 * self.max_hop).contains(&oi) {
            return Err(Error::Value(format!(
                "{NAME}: a hop of {o} slices exceeds the table's reach of {}",
                self.max_hop
            )));
        }
        Ok(self.table[oi as usize * self.d + k])
    }
}

impl SpinHistory {
    #[allow(clippy::too_many_arguments)]
    fn render_multislice(
        &self,
        x: &[C32],
        dz: f32,
        hop: &Hop,
        v: &Vol,
        bi: usize,
        out: &mut [C32],
    ) -> Result<()> {
        let [_, c, d, h, w] = v.shape;
        let plane = h * w;
        let m0 = dz.floor();
        let f = dz - m0;
        let m0 = m0 as i64;
        for ci in 0..c {
            let base = (bi * c + ci) * d * plane;
            for k in 0..d {
                let (oa, ob) = (-m0, -m0 - 1);
                let (ga, gb) = (hop.gain(oa, k)?, hop.gain(ob, k)?);
                let sa = (k as i64 + oa).clamp(0, d as i64 - 1) as usize;
                let sb = (k as i64 + ob).clamp(0, d as i64 - 1) as usize;
                for i in 0..plane {
                    let (za, zb) = (x[base + sa * plane + i], x[base + sb * plane + i]);
                    out[base + k * plane + i] = (za * ga) * (1.0 - f) + (zb * gb) * f;
                }
            }
        }
        Ok(())
    }

    fn render_volume(
        &self,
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
    fn run(&self, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
        let [b, c, d, h, w] = v.shape;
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
            out.copy_from_slice(x);
            return Ok(());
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
        let dz_of = |p: usize| (0..b).map(|bi| dz[bi * n_shots + p]).collect::<Vec<f32>>();
        let (k_a, k_b, axes): (Vec<C32>, Vec<C32>, &[usize]) = if multislice {
            let max_hop = (self.peak_dz_mm / pitch).ceil() as i64 + 1;
            let offsets: Vec<i64> = (-max_hop..=max_hop).collect();
            let (first, start) = shot_times(&times, &shots, (d, h), n_shots);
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
            let table = |p: usize| -> Vec<f32> {
                (0..nd)
                    .map(|i| {
                        if i / d == max_hop as usize {
                            0.0
                        } else {
                            excess_gain(dt[i * n_shots + p], tr_s, t1_s, fa) as f32
                        }
                    })
                    .collect()
            };
            let ones = vec![1f32; nd];
            let run = |weights: &dyn Fn(usize) -> Vec<f32>| {
                assemble(v, &shots, n_shots, &[2, 3], |p, tmp| {
                    let tab = weights(p);
                    let hop = Hop {
                        table: &tab,
                        max_hop,
                        d,
                    };
                    let dzp = dz_of(p);
                    for (bi, z) in dzp.iter().enumerate() {
                        self.render_multislice(x, *z, &hop, v, bi, tmp)?;
                    }
                    Ok(())
                })
            };
            (run(&|_| ones.clone())?, run(&table)?, &[2, 3])
        } else {
            let inflow = excess_gain(f64::INFINITY, tr_s, t1_s, fa) as f32;
            let run = |ex: Option<f32>| {
                assemble(v, &shots, n_shots, &[1, 2, 3], |p, tmp| {
                    self.render_volume(x, &dz_of(p), ex, v, tmp)
                })
            };
            (run(None)?, run(Some(inflow))?, &[1, 2, 3])
        };
        let lines = d * h;
        for (i, ((o, a), bk)) in out.iter_mut().zip(&k_a).zip(&k_b).enumerate() {
            *o = *a + *bk * qn[(i / w) % lines];
        }
        transform_inplace(out, &[b * c, d, h, w], axes, Dir::Inverse, Conv::Centred)
    }
}
