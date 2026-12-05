//! The object support, one owner for the owners' two copies: `transmit_signal.object_support`
//! (`floor` 0) and `magic_angle._anatomy_support`'s threshold (`floor` 1e-8, then its empty-image
//! fallback): per sample, a pixel whose `|x|` maximised over the coils exceeds `0.05` of the
//! sample's peak (floored at `floor`). A NaN anywhere makes the sample's peak NaN and its support
//! empty, as torch's `amax`. Returns `B H W` zeros and ones.

/// `SUPPORT_FRACTION` of both owners.
const FRACTION: f32 = 0.05;

fn nan_max(m: f32, v: f32) -> f32 {
    if m.is_nan() || v.is_nan() {
        f32::NAN
    } else {
        m.max(v)
    }
}

pub(super) fn object_support(x: &[super::C32], [b, c, h, w]: [usize; 4], floor: f32) -> Vec<f32> {
    let n = h * w;
    let mut s = Vec::with_capacity(b * n);
    for sample in x.chunks(c * n).take(b) {
        let mag: Vec<f32> = (0..n)
            .map(|p| {
                (0..c).fold(f32::NEG_INFINITY, |m, k| {
                    nan_max(m, sample[k * n + p].norm())
                })
            })
            .collect();
        let peak = mag.iter().fold(f32::NEG_INFINITY, |m, &v| nan_max(m, v));
        let peak = if peak.is_nan() { peak } else { peak.max(floor) };
        let cut = FRACTION * peak;
        s.extend(mag.iter().map(|&m| f32::from(u8::from(m > cut))));
    }
    s
}
