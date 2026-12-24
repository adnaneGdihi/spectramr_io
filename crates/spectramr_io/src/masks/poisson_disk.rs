//! The `poisson_disk` accelerator family (`accelerators/poisson_disk.py`): a master pattern of
//! dart-thrown points at one fixed radius, the ACS patch first, then the first `remaining` points
//! the patch has not already set, then the exact-budget top-up.
//!
//! The owner's grid lookup (`+-2` cells of side `r / sqrt 2`) answers exactly "is any earlier
//! point closer than `r`", so the throw is a disc test on the occupied bins. Given the owner's
//! master pattern and its budget permutation the mask is bitwise the owner's; the native throw
//! draws its candidates from the stream (uniforms `index 2^32 + 2 k` for `y` and `+ 1` for `x`,
//! the device's too), equal to NumPy's `integers` in distribution only. Only the first `need`
//! points are drawn: the sequence is a prefix of the owner's whatever the rung, so rungs nest.

use super::super::core::error::{Error, Result};
use super::super::core::lru::Lru;
use super::super::rng::Stream;
use super::rank::ensure_budget;
use super::rules::{center_patch, plane, py_round};

/// Candidates drawn per refill.
const BLOCK: usize = 4096;

/// Whether no occupied bin lies within `r` of `(y, x)`.
fn is_free(occ: &[bool], (h, w): (usize, usize), (y, x): (i64, i64), r: i64) -> bool {
    for dy in -(r - 1)..r {
        let yy = y + dy;
        if yy < 0 || yy >= h as i64 {
            continue;
        }
        for dx in -(r - 1)..r {
            let xx = x + dx;
            if dy * dy + dx * dx < r * r
                && xx >= 0
                && xx < w as i64
                && occ[(yy * w as i64 + xx) as usize]
            {
                return false;
            }
        }
    }
    true
}

/// Throws kept per process; a cascade asks for one plane's throw once per rung.
const KEPT: usize = 32;

type Key = (usize, usize, u64, usize, u64, u64, u64);
/// Per key, the accepted prefix and whether the throw ended on its own (`true`) or on `need`.
static THROWS: Lru<Key> = Lru::fixed(KEPT);

/// The first `need` dart-thrown points of draw `index` in acceptance order as flat bins (fewer once
/// the owner's attempt cap `10 * target` or its density is spent). The sequence does not depend on
/// `need`, so a longer throw serves every shorter rung of the same plane and only a longer
/// request throws again.
pub fn master(
    (h, w): (usize, usize),
    (center_fraction, min_radius, max_density): (f64, usize, f64),
    need: usize,
    s: &Stream,
    index: u64,
) -> Result<Vec<i64>> {
    let key = (
        h,
        w,
        center_fraction.to_bits(),
        min_radius,
        max_density.to_bits(),
        s.seed(),
        index,
    );
    let knobs = (center_fraction, min_radius, max_density);
    let t = THROWS.get_or_make_if(
        key,
        |t: &(Vec<i64>, bool)| t.1 || t.0.len() >= need,
        || throw((h, w), knobs, need, s, index),
    )?;
    Ok(t.0[..need.min(t.0.len())].to_vec())
}

/// One uncached throw; see [`master`].
fn throw(
    (h, w): (usize, usize),
    (center_fraction, min_radius, max_density): (f64, usize, f64),
    need: usize,
    s: &Stream,
    index: u64,
) -> Result<(Vec<i64>, bool)> {
    let total = h * w;
    let target = (total as f64 * max_density) as usize;
    let attempts = target.saturating_mul(10);
    if (attempts as u64).saturating_mul(2) >= 1 << 32 {
        return Err(Error::Value(format!(
            "poisson_disk: {attempts} candidates of a {h}x{w} plane exceed the 2^32 draws of an index"
        )));
    }
    let mut patch = vec![0u8; total];
    center_patch(&mut patch, h, w, center_fraction)?;
    // The owner seeds the throw with the patch only when the ACS is declared.
    let mut occ: Vec<bool> = patch
        .iter()
        .map(|&v| v != 0 && center_fraction > 0.0)
        .collect();
    let mut current = occ.iter().filter(|&&v| v).count();
    let (mut out, mut buf) = (Vec::new(), vec![0f32; 2 * BLOCK]);
    let r = min_radius.max(1) as i64;
    let at = |u: f32, n: usize| ((f64::from(u) * n as f64).floor() as i64).min(n as i64 - 1);
    let mut k = 0;
    while current < target && k < attempts && out.len() < need {
        if k % BLOCK == 0 {
            s.fill_uniform_f32((index << 32) + 2 * k as u64, &mut buf)?;
        }
        let j = k % BLOCK;
        let (y, x) = (at(buf[2 * j], h), at(buf[2 * j + 1], w));
        k += 1;
        if is_free(&occ, (h, w), (y, x), r) {
            let bin = (y * w as i64 + x) as usize;
            occ[bin] = true;
            current += 1;
            if patch[bin] == 0 {
                out.push(bin as i64);
            }
        }
    }
    let ended = out.len() < need;
    Ok((out, ended))
}

/// The mask: the ACS patch, the first `remaining` unset points of `order`, then the top-up to the
/// budget by the owner's permutation `budget_perm`.
pub fn mask(
    (h, w): (usize, usize),
    (center_fraction, fraction): (f64, f64),
    (order, budget_perm): (&[i64], &[i64]),
    out: &mut [u8],
) -> Result<()> {
    plane(out, h, w)?;
    let desired = py_round((h * w) as f64 * fraction).max(1);
    let mut remaining = desired - center_patch(out, h, w, center_fraction)? as i64;
    for &i in order {
        if remaining <= 0 {
            break;
        }
        let b = usize::try_from(i)
            .ok()
            .filter(|&b| b < h * w)
            .ok_or_else(|| Error::Index(format!("index {i} out of range for {}", h * w)))?;
        if out[b] == 0 {
            out[b] = 1;
            remaining -= 1;
        }
    }
    ensure_budget(out, h, w, desired, None, budget_perm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_throw_serves_shorter_rungs_and_a_longer_one_extends_it() {
        let knobs = (0.04, 2, 1.0);
        let s = Stream::from_seed(3);
        let cached = |need| master((24, 24), knobs, need, &s, 5).unwrap();
        let fresh = |need| throw((24, 24), knobs, need, &s, 5).unwrap().0;
        for need in [20, 10, 30, 20] {
            assert_eq!(cached(need), fresh(need), "{need}");
        }
    }
}
