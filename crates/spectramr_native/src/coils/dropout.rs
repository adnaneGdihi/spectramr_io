//! Which coils a coil subset or a coil dropout keeps: one selection rule behind both owners.
//!
//! Both owners pick "the first `k` of an ordering of the coils" ([`mark_first`]):
//! - `CoilDropout` (`data/transforms/coil_subset.py`): with probability `p` it keeps
//!   `count ~ U[min_coils, C - 1]` coils, `randperm(C)[:count]`; draws from torch's global RNG.
//! - `coil_dropout` (Sim2Rank D50, `degradations/catalogue/receive_adc.py`): it drops
//!   `n_drop = min(ceil(theta f C - 1e-9), C // 2)` coils, the `n_drop` smallest of `C` seeded
//!   uniforms (so the dead set is nested in theta); `partial` zeroes them from line
//!   `floor(u_C (D H))` on, in acquisition order.
//!
//! `CoilSubset` keeps a fixed index set ([`subset_keep`]). Given the owners' draws (`*_from`) the
//! result is bitwise theirs. The `*_stream` forms draw from `rng::Stream` instead, keyed by
//! `(seed, index)` with sub-streams `4 index + slot` (slot 0 the firing uniform, 1 the count or
//! first line, 2 the permutation): equal in distribution only.

use super::super::core::error::{Error, Result, positive};
use super::super::rng::Stream;

/// `out[order[..k]] = true`, every other entry false.
pub fn mark_first(order: &[usize], k: usize, out: &mut [bool]) -> Result<()> {
    if k > order.len() || order.iter().any(|&i| i >= out.len()) {
        return Err(Error::Value(format!(
            "cannot mark {k} of an order of {} over {} coils",
            order.len(),
            out.len()
        )));
    }
    out.fill(false);
    for &i in &order[..k] {
        out[i] = true;
    }
    Ok(())
}

/// `CoilDropout.__init__`'s rule for `probability`; the shell's check and [`check_dropout`] share it.
pub fn probability_ok(probability: f64) -> bool {
    (0.0..1.0).contains(&probability)
}

/// Its refusal; `shown` is the value as the caller prints it.
pub fn probability_error(shown: &str) -> Error {
    Error::Value(format!(
        "coil_dropout probability must be in [0, 1), got {shown}."
    ))
}

/// `CoilDropout.__init__`'s rule for `min_coils` (any integer the caller holds).
pub fn min_coils_ok(min_coils: i128) -> bool {
    min_coils >= 1
}

/// Its refusal; `shown` as above.
pub fn min_coils_error(shown: &str) -> Error {
    Error::Value(format!("coil_dropout min_coils must be >= 1, got {shown}."))
}

/// `CoilDropout.__init__`'s checks on typed values, printed in Rust's form.
pub fn check_dropout(probability: f64, min_coils: usize) -> Result<()> {
    if !probability_ok(probability) {
        return Err(probability_error(&probability.to_string()));
    }
    if !min_coils_ok(min_coils as i128) {
        return Err(min_coils_error(&min_coils.to_string()));
    }
    Ok(())
}

/// `_checked_count` for `CoilDropout`: `min_coils` below the served coil count.
pub fn check_served(min_coils: usize, coils: usize) -> Result<()> {
    if min_coils >= coils {
        return Err(Error::Value(format!(
            "data.coils.dropout.min_coils={min_coils} is not below the {coils} coils the subject serves."
        )));
    }
    Ok(())
}

/// `CoilDropout.apply_transform` given its draws: `fired` (`rand() < p`), `count` (`randint`)
/// and `perm` (`randperm(C)`). Not fired keeps every coil.
pub fn dropout_keep_from(
    min_coils: usize,
    fired: bool,
    count: usize,
    perm: &[usize],
    keep: &mut [bool],
) -> Result<()> {
    let coils = keep.len();
    check_served(min_coils, coils)?;
    if !fired {
        keep.fill(true);
        return Ok(());
    }
    if !(min_coils..coils).contains(&count) || perm.len() != coils {
        return Err(Error::Value(format!(
            "count {count} outside [{min_coils}, {coils}) or a permutation of {} coils",
            perm.len()
        )));
    }
    mark_first(perm, count, keep)
}

/// Sample `index`'s first stream position (four per sample) and its permutation of `coils`.
fn sample_perm(stream: &Stream, index: u64, coils: usize) -> Result<(u64, Vec<usize>)> {
    let base = index
        .checked_mul(4)
        .ok_or_else(|| Error::Value("sample index too large".into()))?;
    let mut perm = vec![0u64; coils];
    stream.permutation_into(base + 2, &mut perm)?;
    Ok((base, perm.iter().map(|&p| p as usize).collect()))
}

/// [`dropout_keep_from`] with the draws of sample `index` of `stream`; returns whether it fired.
pub fn dropout_keep_stream(
    stream: &Stream,
    index: u64,
    probability: f64,
    min_coils: usize,
    keep: &mut [bool],
) -> Result<bool> {
    check_dropout(probability, min_coils)?;
    let coils = keep.len();
    check_served(min_coils, coils)?;
    let (base, perm) = sample_perm(stream, index, coils)?;
    let mut u = [0f64];
    stream.fill_uniform_f64(base, &mut u)?;
    let fired = u[0] < probability;
    let mut n = [0u64];
    stream.fill_below((coils - min_coils) as u64, base + 1, &mut n)?;
    dropout_keep_from(min_coils, fired, min_coils + n[0] as usize, &perm, keep)?;
    Ok(fired)
}

/// `CoilSubset.__init__`'s rule for `keep`: not empty, no index below zero, no repeat.
pub fn keep_ok<T: Copy + PartialOrd + Default>(indices: &[T]) -> bool {
    !indices.is_empty()
        && indices.iter().all(|&i| i >= T::default())
        && indices
            .iter()
            .enumerate()
            .all(|(n, v)| !indices[..n].contains(v))
}

/// Its refusal; `shown` is the list as the caller prints it.
pub fn keep_error(shown: &str) -> Error {
    Error::Value(format!(
        "coil_subset keep must be unique indices >= 0, got {shown}."
    ))
}

/// `CoilSubset`: the fixed `indices` (unique, below the served count) kept.
pub fn subset_keep(indices: &[usize], keep: &mut [bool]) -> Result<()> {
    let coils = keep.len();
    if !keep_ok(indices) {
        return Err(keep_error(&format!("{indices:?}")));
    }
    match indices.iter().max() {
        Some(&m) if m >= coils => Err(Error::Value(format!(
            "data.coils.eval_keep={m} is not below the {coils} coils the subject serves."
        ))),
        _ => mark_first(indices, indices.len(), keep),
    }
}

/// D50's `n_drop` for severity `theta`, with its checks on `max_fraction`.
pub fn d50_n_drop(theta: f64, max_fraction: f64, coils: usize) -> Result<usize> {
    positive("max_fraction", max_fraction)?;
    if max_fraction > 0.5 {
        return Err(Error::Value(format!(
            "max_fraction must be <= 0.5, got {max_fraction}"
        )));
    }
    if theta <= 0.0 {
        return Ok(0);
    }
    let n = (theta * max_fraction * coils as f64 - 1e-9).ceil().max(0.0) as usize;
    Ok(n.min(coils / 2))
}

/// D50 given the owner's `u` (`C + 1` float32 uniforms of one sample): `dead` marks the `n_drop`
/// smallest of `u[..C]` (ties by index; the owner's unstable argsort leaves them open), and the
/// return is the first dead line `floor(u[C] * lines)` in float32.
pub fn d50_dead_from(u: &[f32], n_drop: usize, lines: usize, dead: &mut [bool]) -> Result<usize> {
    let c = dead.len();
    if u.len() != c + 1 || n_drop > c {
        return Err(Error::Value(format!(
            "D50 needs {} uniforms and n_drop <= {c}, got {} and {n_drop}",
            c + 1,
            u.len()
        )));
    }
    let mut order: Vec<usize> = (0..c).collect();
    order.sort_by(|&a, &b| u[a].total_cmp(&u[b]).then(a.cmp(&b)));
    mark_first(&order, n_drop, dead)?;
    Ok((u[c] * lines as f32).floor() as usize)
}

/// D50 with the draws of sample `index` of `stream`: a permutation's first `n_drop` coils die (so
/// the set is nested in theta for one sample), the first dead line is uniform in `[0, lines)`.
pub fn d50_dead_stream(
    stream: &Stream,
    index: u64,
    n_drop: usize,
    lines: usize,
    dead: &mut [bool],
) -> Result<usize> {
    let (base, perm) = sample_perm(stream, index, dead.len())?;
    mark_first(&perm, n_drop, dead)?;
    let mut first = [0u64];
    stream.fill_below(lines.max(1) as u64, base + 1, &mut first)?;
    Ok(first[0] as usize)
}
