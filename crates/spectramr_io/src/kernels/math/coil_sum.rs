//! The coil-axis sum of an RSS, one coil at a time: the one owner of its order, for
//! `reduce::rss_eps_threads` (all coils in memory) and `coils::kspace` (one coil image held at a
//! time). Peak memory: none.

use super::Real;
use super::elem::Elem;
use multiversion::multiversion;

/// torch's outer-dimension sum: rows in groups of 16 summed in order, the group sums added in
/// order (bitwise against `torch.sum(dim=0)` from 1 to 100 coils).
pub const COIL_GROUP: usize = 16;

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add_squares<R: Real>(acc: &mut [R], m: &[R]) {
    for (a, &m) in acc.iter_mut().zip(m) {
        *a = *a + m * m;
    }
}

/// `acc += |src|^2`, the magnitudes taken a block at a time by [`Elem::magnitudes`].
fn accumulate<M: Elem>(acc: &mut [M::R], src: &[M]) {
    let mut m = [M::R::ZERO; 256];
    for (a, z) in acc.chunks_mut(256).zip(src.chunks(256)) {
        let m = &mut m[..z.len()];
        M::magnitudes(z, m);
        add_squares(a, m);
    }
}

/// Adds coil `k`, coils given in order from 0: `acc` holds the first group and every finished one,
/// `part` the group being summed (as long as `acc`, or empty for at most [`COIL_GROUP`] coils).
/// Both start at zero.
pub fn add_coil<M: Elem>(acc: &mut [M::R], part: &mut [M::R], k: usize, x: &[M]) {
    if k < COIL_GROUP {
        return accumulate::<M>(acc, x);
    }
    if k.is_multiple_of(COIL_GROUP) {
        fold_group(acc, part);
    }
    accumulate::<M>(part, x);
}

/// `acc += part`, `part` back to zero for the next group.
fn fold_group<R: Real>(acc: &mut [R], part: &mut [R]) {
    for (a, b) in acc.iter_mut().zip(part) {
        *a = *a + std::mem::replace(b, R::ZERO);
    }
}

/// `acc = sqrt(acc + eps)` once every coil is in; `part` is left at zero.
pub fn finish_rss<R: Real>(acc: &mut [R], part: &mut [R], eps: R) {
    fold_group(acc, part);
    for a in acc {
        *a = (*a + eps).sqrt();
    }
}
