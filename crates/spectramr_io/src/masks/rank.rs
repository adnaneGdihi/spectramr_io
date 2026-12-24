//! Rankings truncated by budget: the top-K scatter, the budget top-up of
//! `budget._ensure_sample_budget`, the first-hit ladder of `trajectory_ladder.NestedTrajectoryLadder`
//! and the first-drop map of `first_drop._first_drop_map`. Indices are int64, as torch holds them.

use super::super::core::error::{Error, Result};
use super::rules::{line_any, lines_of, plane, set_line};

fn index(i: i64, n: usize) -> Result<usize> {
    usize::try_from(i)
        .ok()
        .filter(|&u| u < n)
        .ok_or_else(|| Error::Index(format!("index {i} out of range for {n}")))
}

/// Sets `mask[ranking[..k]]` (flat bins), `k` capped at the ranking's length.
pub fn scatter_points(mask: &mut [u8], ranking: &[i64], k: usize) -> Result<()> {
    for &i in &ranking[..k.min(ranking.len())] {
        let i = index(i, mask.len())?;
        mask[i] = 1;
    }
    Ok(())
}

/// Sets the lines `ranking[..k]` along `rows` (`true`: rows, the owners' `"y"`).
pub fn scatter_lines(
    mask: &mut [u8],
    h: usize,
    w: usize,
    rows: bool,
    ranking: &[i64],
    k: usize,
) -> Result<()> {
    let (n, _) = lines_of(h, w, rows);
    for &l in &ranking[..k.min(ranking.len())] {
        set_line(mask, h, w, rows, index(l, n)?, 1);
    }
    Ok(())
}

/// `idx` reordered by `key` ascending, stable (`argsort(..., stable=True)`).
pub fn stable_by_key(mut idx: Vec<i64>, key: impl Fn(i64) -> f32) -> Vec<i64> {
    idx.sort_by(|&a, &b| key(a).total_cmp(&key(b)));
    idx
}

/// `_ensure_sample_budget` on one plane: add or drop whole lines (`line_rows = Some(rows)`) or
/// points by the fixed `priority` (a permutation of the lines or of the bins), then set DC. The
/// owner returns before setting DC on its early exits, and so does this.
pub fn ensure_budget(
    mask: &mut [u8],
    h: usize,
    w: usize,
    desired: i64,
    line_rows: Option<bool>,
    priority: &[i64],
) -> Result<()> {
    plane(mask, h, w)?;
    if desired <= 0 {
        return Ok(());
    }
    let total = h * w;
    let desired = desired.min(total as i64);
    let current = mask.iter().filter(|&&v| v != 0).count() as i64;
    let diff = desired - current;
    if diff == 0 {
        return Ok(());
    }
    match line_rows {
        Some(rows) => {
            let (n, per) = lines_of(h, w, rows);
            if priority.len() != n {
                return Err(Error::Value(format!(
                    "line priority of {} for {n} lines",
                    priority.len()
                )));
            }
            let sampled: Vec<bool> = (0..n).map(|l| line_any(mask, h, w, rows, l)).collect();
            let want = |on: bool| -> Result<Vec<usize>> {
                priority
                    .iter()
                    .map(|&l| index(l, n))
                    .filter(|l| l.as_ref().map_or(true, |&l| sampled[l] == on))
                    .collect()
            };
            if diff > 0 {
                let free = want(false)?;
                if free.is_empty() {
                    return Ok(());
                }
                let k = (diff as usize).div_ceil(per).min(free.len());
                free[..k]
                    .iter()
                    .for_each(|&l| set_line(mask, h, w, rows, l, 1));
            } else {
                let held = want(true)?;
                let k = ((-diff) as usize).div_ceil(per);
                if held.len() <= k {
                    return Ok(());
                }
                held[held.len() - k..]
                    .iter()
                    .for_each(|&l| set_line(mask, h, w, rows, l, 0));
            }
        }
        None => {
            if priority.len() != total {
                return Err(Error::Value(format!(
                    "point priority of {} for {total} bins",
                    priority.len()
                )));
            }
            let on = |want: u8| -> Result<Vec<usize>> {
                let mut v = Vec::new();
                for &i in priority {
                    let i = index(i, total)?;
                    if (mask[i] != 0) == (want != 0) {
                        v.push(i);
                    }
                }
                Ok(v)
            };
            if diff > 0 {
                let free = on(0)?;
                if free.is_empty() {
                    return Ok(());
                }
                free[..(diff as usize).min(free.len())]
                    .iter()
                    .for_each(|&i| mask[i] = 1);
            } else {
                let held = on(1)?;
                let k = (-diff) as usize;
                if held.len() <= k {
                    return Ok(());
                }
                held[held.len() - k..].iter().for_each(|&i| mask[i] = 0);
            }
        }
    }
    mask[(h / 2) * w + w / 2] = 1;
    Ok(())
}

/// The first-hit ranking of one trajectory ordering on an `(h, w)` grid, with an ACS core.
pub struct Ladder {
    h: usize,
    w: usize,
    quantum: usize,
    first: Vec<i64>,
    core: Vec<u8>,
    core_bins: usize,
    hits: Vec<i64>,
}

impl Ladder {
    /// `rows[s]`, `cols[s]`: the grid bin of sample `s` in acquisition order; `core` the
    /// `(h, w)` bins kept at every rung below the identity.
    pub fn new(
        rows: &[i64],
        cols: &[i64],
        h: usize,
        w: usize,
        quantum: usize,
        core: &[u8],
    ) -> Result<Self> {
        plane(core, h, w)?;
        if quantum < 1 || rows.len() != cols.len() {
            return Err(Error::Value(format!(
                "quantum {quantum}, {} rows against {} cols",
                rows.len(),
                cols.len()
            )));
        }
        let n = rows.len() as i64;
        let mut first = vec![n; h * w];
        for (s, (&r, &c)) in rows.iter().zip(cols).enumerate() {
            let b = index(r, h)? * w + index(c, w)?;
            first[b] = first[b].min(s as i64);
        }
        let mut hits: Vec<i64> = first
            .iter()
            .zip(core)
            .filter(|&(&f, &k)| k == 0 && f < n)
            .map(|(&f, _)| f)
            .collect();
        hits.sort_unstable();
        let core_bins = core.iter().filter(|&&k| k != 0).count();
        Ok(Self {
            h,
            w,
            quantum,
            first,
            core: core.to_vec(),
            core_bins,
            hits,
        })
    }

    /// Per bin, the index of the first sample to land in it (the sample count when none does).
    pub fn first(&self) -> &[i64] {
        &self.first
    }

    /// The `(h, w)` bins kept at every rung below the identity.
    pub fn core(&self) -> &[u8] {
        &self.core
    }

    /// Fraction of the grid the whole ordering reaches.
    pub fn ceiling(&self) -> f64 {
        (self.core_bins + self.hits.len()) as f64 / (self.h * self.w) as f64
    }

    /// Smallest whole-quantum prefix whose mask holds `fraction` of the grid; raises if none.
    pub fn sample_count(&self, fraction: f64) -> Result<usize> {
        let bins = (self.h * self.w) as f64;
        let need = (fraction * bins - 1e-9).ceil() as i64 - self.core_bins as i64;
        if need <= 0 {
            return Ok(0);
        }
        let need = need as usize;
        if need > self.hits.len() {
            return Err(Error::Value(format!(
                "a {}x{} grid needs {:.1}% of k-space, but the trajectory covers at most {:.1}%",
                self.h,
                self.w,
                fraction * 100.0,
                self.ceiling() * 100.0
            )));
        }
        let samples = self.hits[need - 1] as usize + 1;
        Ok(samples.div_ceil(self.quantum) * self.quantum)
    }

    /// The core plus every bin hit by the first `samples` samples.
    pub fn mask_into(&self, samples: usize, out: &mut [u8]) -> Result<()> {
        plane(out, self.h, self.w)?;
        for ((o, &f), &k) in out.iter_mut().zip(&self.first).zip(&self.core) {
            *o = u8::from(f < samples as i64 || k != 0);
        }
        Ok(())
    }
}

/// `_first_drop_map` from the raw masks of `t` timesteps (`(t, h, w)`): the first timestep
/// each bin is absent, `t` when never.
pub fn first_drop(masks: &[u8], t: usize, h: usize, w: usize, out: &mut [i16]) -> Result<()> {
    if t > i16::MAX as usize || masks.len() != t * h * w || out.len() != h * w {
        return Err(Error::Value(format!(
            "{} mask bins and {} outputs for {t} steps of {h}x{w}",
            masks.len(),
            out.len()
        )));
    }
    out.fill(t as i16);
    for (s, m) in masks.chunks_exact(h * w).enumerate() {
        for (o, &v) in out.iter_mut().zip(m) {
            if v == 0 && *o == t as i16 {
                *o = s as i16;
            }
        }
    }
    Ok(())
}
