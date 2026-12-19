//! The two quantile rules of the data layer, each named for its owner.
//!
//! - [`quantile_torch`]: `core/quantile.py::robust_quantile(x, q)` with `dim=None`, i.e.
//!   `torch.quantile` (linear) on the flattened input, stride-decimated above `max_elems`. The
//!   rank `q * (n - 1)` follows the installed torch: in the data dtype (<= 2.13) or in float64
//!   after rounding `q` to the data dtype (2.14), as [`set_torch_ranks_in_input_dtype`] was told
//!   by `core/native_extension.py`. The interpolation is
//!   torch's CPU `lerp`, which on its AVX2/AVX-512 kernels is fused:
//!   `fma(w, hi - lo, lo)` for `|w| < 0.5`, else `fma(w - 1, hi - lo, hi)`.
//! - [`percentile_numpy`]: `np.percentile(values, percentiles)` (method `linear`) as
//!   `RescaleIntensity` calls it, with the percentiles given as a tuple (so `q = p / 100` in
//!   float64 for float32 data too). The result is float64. NumPy's index rule is reproduced,
//!   including that a rank at or above `n - 1` interpolates the maximum with itself with weight
//!   `virtual + 1`, which turns an infinite maximum into NaN (`np.percentile([1, inf], 100)` is NaN).
//!
//! Both return NaN when any element is NaN. Equivalence: bitwise, except that when `-0.0` and
//! `0.0` tie at a selected rank either sign may be returned (the owners leave it unspecified too).
//! Scratch: `quantile_torch` takes one copy of the (decimated) input, `n` elements;
//! `percentile_numpy` copies only the histogram buckets that hold its ranks, and nothing at
//! percentiles 0 and 100 alone, which one extremum pass answers.

use super::super::super::core::error::{Error, Result};
use super::super::math::Real;
use super::bracket::{Bracket, stats_bracketed};
use super::order::{Ordered, any_nan, stats_at, stats_of};
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};

/// torch's `QUANTILE_MAX_ELEMS` (`core/quantile.py`), the default decimation threshold.
pub const QUANTILE_MAX_ELEMS: usize = 1 << 24;

/// torch's CPU `lerp(lo, hi, w)` (fused form).
#[inline]
pub fn lerp_torch<T: Real>(lo: T, hi: T, w: T) -> T {
    let d = hi - lo;
    if w.abs() < T::from_f64(0.5) {
        w.mul_add(d, lo)
    } else {
        (w - T::ONE).mul_add(d, hi)
    }
}

/// Elements `robust_quantile` keeps: every `ceil(n / max_elems)`-th when `n > max_elems`.
pub fn decimated_len(n: usize, max_elems: usize) -> usize {
    if n > max_elems && max_elems > 0 {
        n.div_ceil(n.div_ceil(max_elems))
    } else {
        n
    }
}

fn check_quantile(n: usize, q: f64, max_elems: usize) -> Result<()> {
    if n == 0 {
        return Err(Error::Value(
            "quantile() input tensor must be non-empty".into(),
        ));
    }
    if !(0.0..=1.0).contains(&q) {
        return Err(Error::Value(format!(
            "quantile() q must be in the range [0, 1] but got {q}"
        )));
    }
    if max_elems == 0 {
        return Err(Error::Value("max_elems must be positive".into()));
    }
    Ok(())
}

const RANK_UNSET: u8 = 0;
const RANK_IN_DTYPE: u8 = 1;
const RANK_IN_F64: u8 = 2;
/// How the installed torch ranks. `core/native_extension.py` sets it at import from
/// `core/quantile.py::_torch_ranks_in_input_dtype`, the owner of that fact; the extension never
/// imports torch itself (it must load under address-space caps where libtorch cannot).
static RANK_RULE: AtomicU8 = AtomicU8::new(RANK_UNSET);

/// Record whether torch ranks in the data dtype (<= 2.13) or in float64 (2.14).
pub fn set_torch_ranks_in_input_dtype(in_dtype: bool) {
    let rule = if in_dtype { RANK_IN_DTYPE } else { RANK_IN_F64 };
    RANK_RULE.store(rule, AtomicOrdering::SeqCst);
}

/// The rule in force: `Some(true)` torch <= 2.13, `Some(false)` 2.14, `None` never set.
pub fn torch_ranks_in_input_dtype() -> Option<bool> {
    match RANK_RULE.load(AtomicOrdering::SeqCst) {
        RANK_IN_DTYPE => Some(true),
        RANK_IN_F64 => Some(false),
        _ => None,
    }
}

fn rank_rule() -> Result<u8> {
    match RANK_RULE.load(AtomicOrdering::SeqCst) {
        // Pure-Rust tests have no torch to ask; they pin the torch <= 2.13 rule.
        RANK_UNSET if cfg!(test) => Ok(RANK_IN_DTYPE),
        RANK_UNSET => Err(Error::Value(
            "quantile rank rule not set: import spectramr.core.native_extension first".into(),
        )),
        r => Ok(r),
    }
}

/// The two ranks and the weight of `robust_quantile` over `m` elements. torch <= 2.13 ranks in
/// the data dtype, `f32(q) * f32(m - 1)`; torch 2.14 ranks `f64(f32(q)) * (m - 1)` in float64
/// and casts the weight to the data dtype.
pub(crate) fn ranks_of<T: Real>(q: f64, m: usize) -> Result<(usize, usize, T)> {
    if rank_rule()? == RANK_IN_F64 {
        let pos = T::from_f64(q).to_f64() * (m - 1) as f64;
        return Ok((
            pos.floor() as usize,
            pos.ceil() as usize,
            T::from_f64(pos - pos.floor()),
        ));
    }
    let pos = T::from_f64(q) * T::from_f64((m - 1) as f64);
    let (lo, hi) = (pos.floor().to_f64() as usize, pos.ceil().to_f64() as usize);
    Ok((lo, hi, pos - pos.floor()))
}

/// Whether ranks are taken in float64 (torch 2.14's rule) rather than in the data dtype.
pub fn ranks_in_f64() -> Result<bool> {
    Ok(rank_rule()? == RANK_IN_F64)
}

/// The float32 ranks and weight of an undecimated `robust_quantile` over `n` elements (what a
/// device selection takes): the checks of [`quantile_torch`], then `ranks_of`.
pub fn torch_ranks_f32(q: f64, n: usize, max_elems: usize) -> Result<(usize, usize, f32)> {
    check_quantile(n, q, max_elems)?;
    if n > max_elems {
        return Err(Error::Unsupported(format!(
            "a device quantile over {n} elements (decimated above {max_elems}) is not served"
        )));
    }
    ranks_of::<f32>(q, n)
}

/// `robust_quantile(x, q, max_elems=max_elems)`; `scratch` holds `decimated_len(x.len(), max_elems)`.
pub fn quantile_torch<T: Real + Ordered>(
    x: &[T],
    q: f64,
    max_elems: usize,
    scratch: &mut [T],
) -> Result<T> {
    check_quantile(x.len(), q, max_elems)?;
    let m = decimated_len(x.len(), max_elems);
    if scratch.len() != m {
        return Err(Error::Value(format!(
            "scratch has {} elements, need {m}",
            scratch.len()
        )));
    }
    let step = if x.len() > max_elems {
        x.len().div_ceil(max_elems)
    } else {
        1
    };
    for (s, v) in scratch.iter_mut().zip(x.iter().step_by(step)) {
        *s = *v;
    }
    if any_nan(scratch) {
        return Ok(T::NAN);
    }
    let (lo_i, hi_i, w) = ranks_of::<T>(q, m)?;
    let mut v = [scratch[0]; 2];
    if lo_i == hi_i {
        stats_at(scratch, &[lo_i], &mut v[..1]);
        v[1] = v[0];
    } else {
        stats_at(scratch, &[lo_i, hi_i], &mut v);
    }
    Ok(lerp_torch(v[0], v[1], w))
}

/// [`quantile_torch`] without copying `x` when it is not decimated (`x.len() <= max_elems`): the
/// two ranks are bracketed and selected in one threaded read ([`stats_bracketed`]); bitwise the
/// same value at any thread count. A decimated `x` takes the copying path (`max_elems` elements).
pub fn quantile_torch_threads<T: Real + Ordered>(
    x: &[T],
    q: f64,
    max_elems: usize,
    threads: usize,
) -> Result<T> {
    check_quantile(x.len(), q, max_elems)?;
    if x.len() > max_elems {
        let mut scratch = vec![x[0]; decimated_len(x.len(), max_elems)];
        return quantile_torch(x, q, max_elems, &mut scratch);
    }
    let (lo_i, hi_i, w) = ranks_of::<T>(q, x.len())?;
    let mut v = [x[0]; 2];
    let ranks: &[usize] = if lo_i == hi_i { &[lo_i] } else { &[lo_i, hi_i] };
    if stats_bracketed(x, ranks, &mut v[..ranks.len()], threads) == Bracket::Nan {
        return Ok(T::NAN);
    }
    if lo_i == hi_i {
        v[1] = v[0];
    }
    Ok(lerp_torch(v[0], v[1], w))
}

/// numpy's `_get_indexes` and `_lerp` weight for percentile `p` of `n` values: floor and floor + 1,
/// both the last index at or above `n - 1` (weight `virtual + 1`), both 0 below 0.
pub(crate) fn index_numpy(n: usize, p: f64) -> (usize, usize, f64) {
    let last = (n - 1) as f64;
    let virt = last * (p / 100.0);
    if virt >= last {
        (n - 1, n - 1, virt + 1.0)
    } else if virt < 0.0 {
        (0, 0, virt)
    } else {
        let f = virt.floor();
        (f as usize, f as usize + 1, virt - f)
    }
}

/// numpy's `_lerp` in float64 from a difference taken in the dtype.
fn lerp_numpy<T: Real>(a: T, b: T, t: f64) -> f64 {
    let diff = (b - a).to_f64();
    if t >= 0.5 {
        b.to_f64() - diff * (1.0 - t)
    } else {
        a.to_f64() + diff * t
    }
}

/// `np.percentile(values, percentiles)` (linear) into `out` (float64, one per percentile).
/// `values` is read, not reordered. Percentiles 0 and 100 alone take one extremum pass
/// ([`percentile_ends`]), the rest the select ([`percentile_select`]); bitwise the same.
pub fn percentile_numpy<T: Real + Ordered>(
    values: &[T],
    percentiles: &[f64],
    out: &mut [f64],
) -> Result<()> {
    check_percentile(values.len(), percentiles, out.len())?;
    if !percentile_ends(values, percentiles, out) {
        percentile_select(values, percentiles, out);
    }
    Ok(())
}

/// numpy's linear plan of `percentiles` over `n` values, after [`percentile_numpy`]'s checks: per
/// percentile the two order-statistic indices and the weight ([`index_numpy`]). A device path
/// gathers the two order statistics from a sort and interpolates as `lerp_numpy` does.
pub fn percentile_plan(n: usize, percentiles: &[f64]) -> Result<Vec<(usize, usize, f64)>> {
    check_percentile(n, percentiles, percentiles.len())?;
    Ok(percentiles.iter().map(|&p| index_numpy(n, p)).collect())
}

fn check_percentile(n: usize, percentiles: &[f64], out: usize) -> Result<()> {
    if n == 0 {
        return Err(Error::Value("percentile of an empty array".into()));
    }
    if out != percentiles.len() {
        return Err(Error::Value(
            "percentile: out must match percentiles".into(),
        ));
    }
    if percentiles.iter().any(|p| !(0.0..=100.0).contains(p)) {
        return Err(Error::Value(
            "Percentiles must be in the range [0, 100]".into(),
        ));
    }
    Ok(())
}

/// Percentiles 0 and 100 from [`min_max_by`](super::min_max_by): their ranks are 0, 1 and
/// `n - 1`, and rank 1 enters only at p = 0, with weight 0, as `(b - a) * 0`. For every `b` in
/// `[min, max]` that is `+0` once `max - min` is finite in the dtype (rounding is monotone), so the
/// minimum stands in for rank 1 exactly; a tied zero's sign is erased by the `+ 0` (p = 0, `n > 1`)
/// and by `b - (b - b) * (1 - t)` (p = 100). Declines on NaN or a non-finite range.
pub(super) fn percentile_ends<T: Real + Ordered>(
    values: &[T],
    percentiles: &[f64],
    out: &mut [f64],
) -> bool {
    if !percentiles.iter().all(|&p| p == 0.0 || p == 100.0) {
        return false;
    }
    let Some((lo, hi)) = super::min_max_by(values, |v| v) else {
        return false;
    };
    if !(hi - lo).to_f64().is_finite() {
        return false;
    }
    let last = values.len() - 1;
    let at = |k: usize| if k == last { hi } else { lo };
    for (o, &p) in out.iter_mut().zip(percentiles) {
        let (prev, next, t) = index_numpy(values.len(), p);
        *o = lerp_numpy(at(prev), at(next), t);
    }
    true
}

/// [`percentile_numpy`] by the select ([`stats_of`]) at every rank; arguments already checked.
pub(super) fn percentile_select<T: Real + Ordered>(
    values: &[T],
    percentiles: &[f64],
    out: &mut [f64],
) {
    if any_nan(values) {
        out.fill(f64::NAN);
        return;
    }
    let plan: Vec<(usize, usize, f64)> = percentiles
        .iter()
        .map(|&p| index_numpy(values.len(), p))
        .collect();
    let mut ranks: Vec<usize> = plan.iter().flat_map(|&(a, b, _)| [a, b]).collect();
    ranks.sort_unstable();
    ranks.dedup();
    let mut stats = vec![values[0]; ranks.len()];
    stats_of(values, &ranks, &mut stats);
    let at = |k: usize| stats[ranks.partition_point(|&r| r < k)];
    for (o, &(prev, next, t)) in out.iter_mut().zip(&plan) {
        *o = lerp_numpy(at(prev), at(next), t);
    }
}
