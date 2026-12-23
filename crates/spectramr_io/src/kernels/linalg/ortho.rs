//! Orthonormalisation of the columns of a tall matrix through the Cholesky factor of its Gram.

use super::C64;

/// The squared pivot of a unit column under which it is rounding of the earlier ones.
const DEPENDENT: f64 = 1e-13;

/// `y <- y D L^-H` with `L L^H = D G D`, `D` the reciprocal square roots of `G`'s diagonal. A column
/// that depends on the earlier ones (a pivot at rounding level) becomes 0.
pub fn orthonormalize(k: usize, g: &mut [C64], y: &mut [C64]) {
    let scale = |v: f64| if v == 0.0 { 0.0 } else { v.sqrt().recip() };
    let d: Vec<f64> = (0..k).map(|j| scale(g[j * k + j].re)).collect();
    // Right-looking Cholesky of D G D in the lower triangle; a bad pivot spreads NaN.
    for x in 0..k * k {
        g[x] *= d[x / k] * d[x % k];
    }
    for j in 0..k {
        // NaN compares false and spreads; an infinite pivot zeroes its column.
        let v = g[j * k + j].re;
        let p = if v <= DEPENDENT {
            f64::INFINITY
        } else {
            v.sqrt()
        };
        g[j * k + j] = C64::new(p, 0.0);
        for r in j + 1..k {
            g[r * k + j] /= p;
        }
        for r in j + 1..k {
            for c in j + 1..=r {
                let v = g[r * k + j] * g[c * k + j].conj();
                g[r * k + c] -= v;
            }
        }
    }
    for row in y.chunks_mut(k) {
        for j in 0..k {
            let mut v = row[j] * d[j];
            for c in 0..j {
                v -= row[c] * g[j * k + c].conj();
            }
            row[j] = v / g[j * k + j].re;
        }
    }
}
