//! The object support, one owner for the owners' two copies: `transmit_signal.object_support`
//! (`floor` 0) and `magic_angle._anatomy_support`'s threshold (`floor` 1e-8, then its empty-image
//! fallback): per sample, a pixel whose `|x|` maximised over the coils exceeds `0.05` of the
//! sample's peak (floored at `floor`). A NaN anywhere makes the sample's peak NaN and its support
//! empty, as torch's `amax`. Returns `B H W` zeros and ones.

use super::super::kernels::math::elementwise::magnitude_threads;
use super::super::kernels::select::peak_abs;

/// `SUPPORT_FRACTION` of both owners.
const FRACTION: f32 = 0.05;

pub(super) fn object_support(x: &[super::C32], shape: [usize; 4], floor: f32) -> Vec<f32> {
    let [b, c, h, w] = shape;
    let n = h * w;
    if c * n == 0 {
        return object_support_by(|_| 0.0, shape, floor);
    }
    let mut s = Vec::with_capacity(b * n);
    let mut plane = vec![0f32; n];
    for sample in x.chunks_exact(c * n).take(b) {
        // `|x|` a coil plane at a time through the SIMD magnitude (the same hypot as `cabs`).
        let mut mag = vec![0f32; n];
        for (k, coil) in sample.chunks_exact(n).enumerate() {
            magnitude_threads(coil, &mut plane, 1).expect("equal lengths");
            coil_max(&mut mag, &plane, k == 0);
        }
        threshold(&mut s, &mag, floor);
    }
    s
}

/// `mag = max(mag, v)` elementwise (`first`: `mag = v`), a NaN kept as `peak_abs` keeps it.
fn coil_max(mag: &mut [f32], v: &[f32], first: bool) {
    for (m, &v) in mag.iter_mut().zip(v) {
        let v = v.abs();
        if first || v.is_nan() || (!m.is_nan() && v > *m) {
            *m = v;
        }
    }
}

/// Appends the 0/1 support of one sample's coil-maximum `mag`.
fn threshold(s: &mut Vec<f32>, mag: &[f32], floor: f32) {
    let cut = FRACTION * peak_abs(mag, |v| v, floor);
    s.extend(mag.iter().map(|&m| f32::from(u8::from(m > cut))));
}

/// [`object_support`] of the magnitudes `mag(i)` at flat index `i` (a real input's `|x|`).
pub(super) fn object_support_by(
    mag_at: impl Fn(usize) -> f32,
    [b, c, h, w]: [usize; 4],
    floor: f32,
) -> Vec<f32> {
    let n = h * w;
    let mut s = Vec::with_capacity(b * n);
    for at in (0..b).map(|i| i * c * n) {
        // Coil-major, so each coil plane streams once.
        let mut mag = vec![0f32; n];
        let mut v = vec![0f32; n];
        for k in 0..c {
            v.iter_mut()
                .enumerate()
                .for_each(|(p, v)| *v = mag_at(at + k * n + p));
            coil_max(&mut mag, &v, k == 0);
        }
        threshold(&mut s, &mag, floor);
    }
    s
}
