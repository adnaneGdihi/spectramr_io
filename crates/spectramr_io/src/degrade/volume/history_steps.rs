//! Timing helpers of `spin_history`: the steady state, the per-line excitation history and the
//! hop-gain table.

use super::super::super::core::error::{Error, Result};

/// `(M_ss, q)`: the pre-excitation steady state and the per-excitation decay `E1 cos a`.
pub(super) fn steady_state(tr_s: f64, t1_s: f64, alpha: f64) -> (f64, f64) {
    let e1 = (-tr_s / t1_s).exp();
    ((1.0 - e1) / (1.0 - e1 * alpha.cos()), e1 * alpha.cos())
}

/// `excess_gain`: `M_0 / M_ss - 1` of a hop with interval `dt` (`inf` allowed).
pub(super) fn excess_gain(dt: f64, tr_s: f64, t1_s: f64, fa_deg: f64) -> f64 {
    let alpha = fa_deg.to_radians();
    let (m_ss, _) = steady_state(tr_s, t1_s, alpha);
    (1.0 - (1.0 - m_ss * alpha.cos()) * (-dt / t1_s).exp()) / m_ss - 1.0
}

/// `lines_since_hop`: excitations of each `[D, H]` line's spins since its shot began.
pub(super) fn lines_since_hop(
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
pub(super) fn shot_times(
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
pub(super) struct Hop<'a> {
    pub(super) table: &'a [f32],
    pub(super) max_hop: i64,
    pub(super) d: usize,
}

/// `Ok` when a hop of `o` slices lies inside a table of reach `max_hop`.
pub(super) fn reach(o: i64, max_hop: i64) -> Result<()> {
    if !(-max_hop..=max_hop).contains(&o) {
        return Err(Error::Value(format!(
            "{}: a hop of {o} slices exceeds the table's reach of {max_hop}",
            super::history::NAME
        )));
    }
    Ok(())
}

impl Hop<'_> {
    /// The gain of source offset `o` for slice `k`; the plan checked `o` with [`reach`].
    pub(super) fn gain(&self, o: i64, k: usize) -> f32 {
        self.table[(o + self.max_hop) as usize * self.d + k]
    }
}
