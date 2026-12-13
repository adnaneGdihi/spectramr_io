//! The acquired-line budget of `acquired_line_budget.py` (#2160): a fixed ranking of the full
//! support, and per sample the best-ranked lines of its own acquired set at each rung. The
//! first-drop map is `rank::first_drop` (one owner). Equal ranking keys break by index, where the
//! owner's `argsort(descending=True)` leaves ties unspecified. Planes are `u8` (1 set), row-major.

use super::super::core::error::{Error, Result};
use super::rank::first_drop;

/// A full-support cascade reduced to what the budget needs: lines best-first, the lines each rung
/// keeps at full support, the ACS core, and whether distinct rungs keep distinct counts.
pub struct Ranking {
    pub order: Vec<i64>,
    pub kept: Vec<i64>,
    pub core: Vec<u8>,
    pub strict: bool,
}

fn value(msg: String) -> Error {
    Error::Value(msg)
}

/// `order` sorted by `key` descending, equal keys by ascending index.
fn best_first(key: &[i64]) -> Vec<i64> {
    let mut order: Vec<i64> = (0..key.len() as i64).collect();
    order.sort_by(|&a, &b| key[b as usize].cmp(&key[a as usize]).then(a.cmp(&b)));
    order
}

fn drops(cascade: &[u8], t: usize, bins: usize) -> Result<Vec<i16>> {
    let mut out = vec![0i16; bins];
    first_drop(cascade, t, 1, bins, &mut out)?;
    Ok(out)
}

fn kept_per_rung(cascade: &[u8], bins: usize) -> Vec<i64> {
    cascade
        .chunks_exact(bins)
        .map(|r| r.iter().filter(|&&v| v != 0).count() as i64)
        .collect()
}

/// `rank_lines`: the fixed ranking of a nested `(t, n)` cascade of kept lines.
pub fn rank_lines(cascade: &[u8], t: usize, n: usize, strict: bool) -> Result<Ranking> {
    if t == 0 || n == 0 || cascade.len() != t * n {
        return Err(value(format!(
            "{} cascade bins for {t} rungs of {n} lines",
            cascade.len()
        )));
    }
    let fd = drops(cascade, t, n)?;
    let centre = (n / 2) as i64;
    let key: Vec<i64> = (0..n as i64)
        .map(|l| i64::from(fd[l as usize]) * 2 * n as i64 + (2 * n as i64 - 1 - (l - centre).abs()))
        .collect();
    let top = &cascade[(t - 1) * n..];
    let c = centre as usize;
    let left = top[..=c].iter().rev().take_while(|&&v| v != 0).count() as i64;
    let right = top[c..].iter().take_while(|&&v| v != 0).count() as i64;
    let core = (0..n as i64)
        .map(|l| u8::from(l > centre - left && l < centre + right))
        .collect();
    Ok(Ranking {
        order: best_first(&key),
        kept: kept_per_rung(cascade, n),
        core,
        strict,
    })
}

/// `rank_bins`: a nested `(t, h, w)` cascade over its `h * w` bins; `core` (the family's
/// guaranteed core, none when `None`) ranks first, ties by radial distance to the centre bin.
pub fn rank_bins(
    cascade: &[u8],
    t: usize,
    (h, w): (usize, usize),
    core: Option<&[u8]>,
    strict: bool,
) -> Result<Ranking> {
    let bins = h * w;
    if t == 0 || bins == 0 || cascade.len() != t * bins || core.is_some_and(|c| c.len() != bins) {
        return Err(value(format!(
            "{} cascade bins for {t} rungs of {h}x{w}",
            cascade.len()
        )));
    }
    let fd = drops(cascade, t, bins)?;
    let dist: Vec<i64> = (0..bins)
        .map(|b| {
            let (y, x) = (
                (b / w) as i64 - (h / 2) as i64,
                (b % w) as i64 - (w / 2) as i64,
            );
            y * y + x * x
        })
        .collect();
    let span = dist.iter().max().copied().unwrap_or(0) + 1;
    let core: Vec<u8> = core.map_or_else(
        || vec![0; bins],
        |c| c.iter().map(|&v| u8::from(v != 0)).collect(),
    );
    let key: Vec<i64> = (0..bins)
        .map(|b| {
            (i64::from(core[b]) * (t as i64 + 1) + i64::from(fd[b])) * span + (span - 1 - dist[b])
        })
        .collect();
    Ok(Ranking {
        order: best_first(&key),
        kept: kept_per_rung(cascade, bins),
        core,
        strict,
    })
}

/// `acquired_budget`: `(b, t)` lines (or bins) each sample keeps per rung over its acquired set,
/// `round(kept_t * n_acquired / n)` in float32 with half-to-even, lifted top-down when `strict`
/// so distinct rungs keep distinct counts.
pub fn acquired_budget(
    kept: &[i64],
    n_acquired: &[i64],
    n: usize,
    strict: bool,
) -> Result<Vec<i64>> {
    if n == 0 {
        return Err(value("a budget over zero lines".into()));
    }
    let mut out = Vec::with_capacity(kept.len() * n_acquired.len());
    let mut group = vec![0i64; kept.len()];
    for i in 1..kept.len() {
        group[i] = group[i - 1] + i64::from(kept[i] < kept[i - 1]);
    }
    for &a in n_acquired {
        let mut row: Vec<i64> = kept
            .iter()
            .map(|&k| ((k * a) as f32 / n as f32).round_ties_even() as i64)
            .collect();
        if strict {
            // b_t + g_t = max over s >= t of (r_s + g_s), where g_t indexes t's distinct rung.
            let mut top = i64::MIN;
            for (r, g) in row.iter_mut().zip(&group).rev() {
                top = top.max(*r + g);
                *r = top - g;
            }
        }
        out.extend(row);
    }
    Ok(out)
}

fn check_batch(order: &[i64], planes: &[u8], rows: usize) -> Result<usize> {
    let n = order.len();
    if n == 0 || planes.len() != rows * n {
        return Err(value(format!(
            "{} bins for {rows} rows of {n} lines",
            planes.len()
        )));
    }
    let mut seen = vec![false; n];
    for &l in order {
        match usize::try_from(l).ok().filter(|&l| l < n && !seen[l]) {
            Some(l) => seen[l] = true,
            None => {
                return Err(value(
                    "the ranking is not a permutation of the lines".into(),
                ));
            }
        }
    }
    Ok(n)
}

/// Keeps `acquired`'s best-ranked entries (in `order`) up to `budget` and scatters them to `out`.
fn take_ranked(order: &[i64], acquired: &[u8], budget: i64, out: &mut [u8]) {
    let mut left = budget;
    out.fill(0);
    for &l in order {
        if acquired[l as usize] != 0 && left > 0 {
            out[l as usize] = 1;
            left -= 1;
        }
    }
}

/// `budget_lines`: each sample's kept lines `(b, n)` at its rung `timesteps[b]`, over its
/// `acquired` lines only.
pub fn budget_lines(r: &Ranking, timesteps: &[i64], acquired: &[u8], out: &mut [u8]) -> Result<()> {
    let n = check_batch(&r.order, acquired, timesteps.len())?;
    if out.len() != acquired.len() {
        return Err(value("output and acquired lines differ in size".into()));
    }
    let counts: Vec<i64> = acquired
        .chunks_exact(n)
        .map(|a| a.iter().filter(|&&v| v != 0).count() as i64)
        .collect();
    let table = acquired_budget(&r.kept, &counts, n, r.strict)?;
    let t = r.kept.len();
    for (b, &step) in timesteps.iter().enumerate() {
        let s = usize::try_from(step)
            .ok()
            .filter(|&s| s < t)
            .ok_or_else(|| Error::Index(format!("timestep {step} out of range for {t} rungs")))?;
        let span = b * n..(b + 1) * n;
        take_ranked(
            &r.order,
            &acquired[span.clone()],
            table[b * t + s],
            &mut out[span],
        );
    }
    Ok(())
}

/// `dynamic_lines`: each dynamic-mask sample's kept lines. A line ranks by `core` (`(n)`), then
/// its own `draws` (`(b, n)`), then the injected `shuffle` (`(b, n)`, the owner's per-seed
/// `randperm`); `budget` is `(b)`.
pub fn dynamic_lines(
    draws: &[u8],
    acquired: &[u8],
    core: &[u8],
    shuffle: &[i64],
    budget: &[i64],
    out: &mut [u8],
) -> Result<()> {
    let n = core.len();
    let rows = budget.len();
    if n == 0
        || [draws.len(), acquired.len(), shuffle.len(), out.len()]
            .iter()
            .any(|&l| l != rows * n)
    {
        return Err(value(format!(
            "dynamic lines need {rows} rows of {n} lines throughout"
        )));
    }
    let n64 = n as i64;
    for b in 0..rows {
        let span = b * n..(b + 1) * n;
        let key: Vec<i64> = (0..n)
            .map(|l| {
                i64::from(core[l] != 0) * 4 * n64
                    + i64::from(draws[b * n + l] != 0) * 2 * n64
                    + shuffle[b * n + l]
            })
            .collect();
        take_ranked(
            &best_first(&key),
            &acquired[span.clone()],
            budget[b],
            &mut out[span],
        );
    }
    Ok(())
}

/// `core_budget_defect`: why `min_acquired` acquired lines cannot hold the ladder `kept` with an
/// `n_core`-line core (a core-only top rung is a pure low-pass, #1069), or `None`.
pub fn core_budget_defect(
    n_core: i64,
    kept: &[i64],
    num_lines: usize,
    min_acquired: i64,
    strict: bool,
) -> Result<Option<String>> {
    let table = acquired_budget(kept, &[min_acquired], num_lines, strict)?;
    let (Some(&budget), Some(&densest), Some(&top_kept)) =
        (table.last(), table.first(), kept.last())
    else {
        return Err(value("an empty ladder".into()));
    };
    if budget > n_core && densest <= min_acquired {
        return Ok(None);
    }
    let head = format!(
        "data.acquisition.acquired_pe_lines declares a scan with {min_acquired} of {num_lines} lines"
    );
    Ok(Some(if budget > n_core {
        let mut distinct = kept.to_vec();
        distinct.sort_unstable();
        distinct.dedup();
        format!(
            "{head}, too few to keep the ladder's {} distinct rungs at strictly decreasing counts \
             above the {budget}-line top rung (the densest would keep {densest}). Declare fewer \
             rungs in undersampling.acceleration_range",
            distinct.len()
        )
    } else {
        format!(
            "{head}, whose top-rung budget round({top_kept} * {min_acquired} / {num_lines}) = \
             {budget} cannot hold the {n_core}-line ACS core and a line beyond it. Lower \
             undersampling.min_center_fraction so the core fits"
        )
    }))
}
