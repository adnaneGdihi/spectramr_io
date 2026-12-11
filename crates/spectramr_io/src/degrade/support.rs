//! The object support, one owner for the owners' two copies: `transmit_signal.object_support`
//! (`floor` 0) and `magic_angle._anatomy_support`'s threshold (`floor` 1e-8, then its empty-image
//! fallback): per sample, a pixel whose `|x|` maximised over the coils exceeds `0.05` of the
//! sample's peak (floored at `floor`). A NaN anywhere makes the sample's peak NaN and its support
//! empty, as torch's `amax`. Returns `B H W` zeros and ones.

use super::super::kernels::select::peak_abs;

/// `SUPPORT_FRACTION` of both owners.
const FRACTION: f32 = 0.05;

pub(super) fn object_support(x: &[super::C32], shape: [usize; 4], floor: f32) -> Vec<f32> {
    object_support_by(|i| crate::kernels::math::exact::cabs(x[i]), shape, floor)
}

/// [`object_support`] of the magnitudes `mag(i)` at flat index `i` (a real input's `|x|`).
pub(super) fn object_support_by(
    mag: impl Fn(usize) -> f32,
    [b, c, h, w]: [usize; 4],
    floor: f32,
) -> Vec<f32> {
    let n = h * w;
    let mut s = Vec::with_capacity(b * n);
    for at in (0..b).map(|i| i * c * n) {
        let mut coils = vec![0f32; c];
        let mag: Vec<f32> = (0..n)
            .map(|p| {
                coils
                    .iter_mut()
                    .enumerate()
                    .for_each(|(k, v)| *v = mag(at + k * n + p));
                peak_abs(&coils, |v| v, 0.0)
            })
            .collect();
        let peak = peak_abs(&mag, |v| v, floor);
        let cut = FRACTION * peak;
        s.extend(mag.iter().map(|&m| f32::from(u8::from(m > cut))));
    }
    s
}
