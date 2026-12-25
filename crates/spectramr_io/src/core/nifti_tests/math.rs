use super::super::super::convert::{scale_into, swap_in_place};
use super::super::super::nifti_affine::quat_to_rotation;
use super::*;

#[test]
fn quaternion_identity_and_invalid_norm() {
    let f64s =
        |r: [[super::super::super::nifti_x87::F80; 3]; 3]| r.map(|row| row.map(|v| v.to_f64()));
    let r = f64s(quat_to_rotation([0.0, 0.0, 0.0], 1).unwrap());
    assert_eq!(r, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert!(quat_to_rotation([0.6, 0.6, 0.6], 1).is_err());
    // 180 degrees about z: b = c = 0, d = 1, so w = 0.
    let r = f64s(quat_to_rotation([0.0, 0.0, 1.0], 1).unwrap());
    assert_eq!((r[0][0], r[1][1]), (-1.0, -1.0));
}

// Off x86_64 `F80` is f64 (`nifti_x87`), so there is no extended precision to hold.
#[cfg(target_arch = "x86_64")]
#[test]
fn x87_ops_round_in_extended_precision() {
    use super::super::super::nifti_x87::F80;
    let (a, b) = (F80::from_f64(1.0), F80::from_f64(3.0));
    let third = a.div(b);
    // 1/3 in 64-bit mantissa, times 3, is 1 - 2^-64 -> rounds to exactly 1.0 as f64.
    assert_eq!(third.mul(b).to_f64(), 1.0);
    assert_eq!(b.sub(a).to_f64(), 2.0, "fsub must be a - b");
    assert_eq!(a.div(b).to_f64(), 1.0 / 3.0);
    assert_eq!(F80::from_f64(2.0).sqrt().to_f64(), 2f64.sqrt());
    // 1 + 2^-60 survives in 80-bit (64-bit mantissa) and vanishes in f64.
    let tiny = F80::from_f64(2f64.powi(-60));
    assert_eq!(a.add(tiny).sub(a).to_f64(), 2f64.powi(-60));
}

#[test]
fn scaling_is_two_rounded_f64_ops_then_a_cast() {
    let vals: [i16; 5] = [-32768, -1, 0, 1234, 32767];
    let (slope, inter) = (0.1f32 as f64, -3.3f32 as f64);
    for swap in [false, true] {
        let src: Vec<u8> = vals
            .iter()
            .flat_map(|v| {
                if swap {
                    v.to_be_bytes()
                } else {
                    v.to_ne_bytes()
                }
            })
            .collect();
        let mut dst = [0f32; 5];
        scale_into(DType::I16, &src, swap, slope, inter, &mut dst).unwrap();
        for (v, o) in vals.iter().zip(dst) {
            assert_eq!(o.to_bits(), ((*v as f64 * slope + inter) as f32).to_bits());
        }
    }
}

#[test]
fn swap_reverses_each_element() {
    for size in [2usize, 4, 8] {
        let mut b: Vec<u8> = (0..size as u8 * 3).collect();
        let want: Vec<u8> = b
            .chunks(size)
            .flat_map(|c| c.iter().rev().copied())
            .collect();
        swap_in_place(&mut b, size);
        assert_eq!(b, want);
    }
}
