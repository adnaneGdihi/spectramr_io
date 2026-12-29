//! The folds of a brain: an ellipsoid cut by clefts that wind, end and join as sulci do. The clefts lie where a sum
//! of plane waves over the unit sphere is zero, and the distance to that line, in mm, is the sum over its slope. So
//! a cleft has one width from top to bottom and grey matter around it one thickness.
//! `backend/cuda/patient/patient.cu` repeats [`holds`].

/// The direction of each wave, and the factor of the caller's phase in its own.
const WAVES: [[f64; 4]; 9] = [
    [0.3027, 0.128, 0.9444, 1.0],
    [-0.5208, 0.1852, 0.8333, 3.7],
    [0.324, -0.6111, 0.7222, 2.3],
    [0.199, 0.7661, 0.6111, 5.1],
    [-0.7267, -0.471, 0.5, 4.4],
    [0.9085, -0.1527, 0.3889, 7.9],
    [-0.591, 0.7574, 0.2778, 6.2],
    [-0.0778, -0.9829, 0.1667, 9.6],
    [0.7305, 0.6807, 0.0556, 8.3],
];
/// The share of the depth that all clefts have; the rest comes and goes along them.
const EVEN: f64 = 0.72;

/// Whether the point `d` from the centre of [`super::shape::Con::Cleft`] is inside.
pub(super) fn holds(k: &[f64], d: [f64; 3]) -> bool {
    let u = [d[0] / k[4], d[1] / k[5], d[2] / k[6]];
    let r2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    if r2 > 1.0 {
        return false;
    }
    if r2 < 1e-6 {
        return true;
    }
    let r = r2.sqrt();
    let below = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * (1.0 / r - 1.0);
    if below >= k[10] {
        return true;
    }
    let n = [u[0] / r, u[1] / r, u[2] / r];
    let swell = EVEN + (1.0 - EVEN) * (4.0 * n[0] + 3.0 * n[1] - 5.0 * n[2] + k[8]).sin();
    if below >= k[10] * swell {
        return true;
    }
    let (mut sum, mut slope) = (0.0, [0.0; 3]);
    for w in &WAVES {
        let at = k[7] * (n[0] * w[0] + n[1] * w[1] + n[2] * w[2]) + w[3] * k[8];
        let (sn, cs) = at.sin_cos();
        sum += cs;
        slope[0] -= sn * w[0];
        slope[1] -= sn * w[1];
        slope[2] -= sn * w[2];
    }
    // The slope along the sphere, per mm at this depth.
    let out = slope[0] * n[0] + slope[1] * n[1] + slope[2] * n[2];
    let s = [
        (slope[0] - out * n[0]) / k[4],
        (slope[1] - out * n[1]) / k[5],
        (slope[2] - out * n[2]) / k[6],
    ];
    let steep = k[7] / r * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt();
    sum.abs() >= k[9] * steep
}

#[cfg(test)]
#[path = "cleft_tests.rs"]
mod tests;
