//! `torch_normal` against torch 2.14's CPU `randn` (AVX-512 node), bitwise at chosen indices:
//! the first block, the second, and the re-drawn tail when `2 n` is not a multiple of 16.

use super::torch_normal::{MIN_REALS, TorchRandn};

type Golden32 = (u64, usize, &'static [(usize, u32)]);
type Golden64 = (u64, usize, &'static [(usize, u64)]);

/// `view_as_real(torch.randn(n, dtype=complex64, generator=g.manual_seed(seed))).flatten()`.
const GOLDEN32: [Golden32; 3] = [
    (
        0,
        77,
        &[
            (0, 0xbf4b_cc7d),
            (1, 0xbf50_9977),
            (15, 0xbe33_0c6b),
            (16, 0xbf74_db42),
            (137, 0x3da8_9031),
            (138, 0x3f93_3ecf),
            (153, 0x3e1a_7837),
        ],
    ),
    (
        7,
        1000,
        &[
            (0, 0xbf14_75d0),
            (1, 0x3e8f_3bd9),
            (15, 0x3f45_574a),
            (16, 0xbf8f_3f17),
            (1983, 0x3f51_6cb7),
            (1984, 0x3e79_23f7),
            (1999, 0xbd8c_a248),
        ],
    ),
    (
        (1 << 32) + 5,
        9,
        &[
            (0, 0x3fa6_bfa8),
            (1, 0x3ebb_db73),
            (2, 0xbe73_9d88),
            (15, 0x3f9e_1f8c),
            (16, 0x3f06_d1ac),
            (17, 0x3cb7_6056),
        ],
    ),
];

/// The same draws in complex128.
const GOLDEN64: [Golden64; 3] = [
    (
        0,
        77,
        &[
            (0, 0xbffa_23aa_d807_635b),
            (1, 0xbfd0_e433_2b10_6791),
            (15, 0x3fce_9806_1708_68be),
            (16, 0x3fbb_ca35_6b9b_d5f0),
            (137, 0xbfd2_57d4_d1f8_6d31),
            (138, 0x3fbd_d731_199a_67e4),
            (153, 0x3f95_a768_cc9d_9c09),
        ],
    ),
    (
        7,
        1000,
        &[
            (0, 0x3fa7_fdcd_2e2f_c0c0),
            (1, 0x3fa1_0344_418a_785f),
            (15, 0xbfe7_bdb3_42b6_c46f),
            (16, 0x3fb7_4f6b_7bca_7077),
            (1983, 0x3ff2_b5b8_d0a0_a4f2),
            (1984, 0xbfe4_7377_ac39_8c1c),
            (1999, 0x3fcc_c0df_d350_6825),
        ],
    ),
    (
        (1 << 32) + 5,
        9,
        &[
            (0, 0x3fe2_a2a2_9598_07ac),
            (1, 0xbfe0_cadc_be36_3723),
            (2, 0x3fe1_44a3_b644_ef9e),
            (15, 0xbfd1_e636_383d_75f3),
            (16, 0x3ff5_b0e7_9f8f_a692),
            (17, 0x3fc6_d2be_6669_8c59),
        ],
    ),
];

#[test]
fn complex64_draws_are_torchs_bitwise() {
    for (seed, n, want) in GOLDEN32 {
        let d = f32::randn_complex(seed, n).unwrap();
        assert_eq!(d.len(), 2 * n);
        for &(i, bits) in want {
            assert_eq!(d[i].to_bits(), bits, "seed {seed} n {n} index {i}");
        }
    }
}

#[test]
fn complex128_draws_are_torchs_bitwise() {
    for (seed, n, want) in GOLDEN64 {
        let d = f64::randn_complex(seed, n).unwrap();
        for &(i, bits) in want {
            assert_eq!(d[i].to_bits(), bits, "seed {seed} n {n} index {i}");
        }
    }
}

#[test]
fn the_seed_keeps_its_low_32_bits_like_torch() {
    let a = f32::randn_complex(5, 40).unwrap();
    let b = f32::randn_complex((1 << 32) + 5, 40).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, f32::randn_complex(6, 40).unwrap());
}

#[test]
fn a_draw_below_torchs_threshold_is_refused() {
    let err = f32::randn_complex(0, MIN_REALS / 2 - 1).unwrap_err();
    assert!(err.to_string().contains("serially"), "{err}");
    assert!(f64::randn_complex(0, MIN_REALS / 2).is_ok());
    assert!(f32::randn_complex(0, usize::MAX).is_err());
}

#[test]
fn planted_wrong_draws_fail_the_golden() {
    // A plain (uncontracted) Box-Muller or a shifted stream must not pass the golden check.
    let d = f32::randn_complex(0, 77).unwrap();
    let shifted = f32::randn_complex(1, 77).unwrap();
    assert!(
        GOLDEN32[0]
            .2
            .iter()
            .any(|&(i, b)| shifted[i].to_bits() != b)
    );
    let negated: Vec<f32> = d.iter().map(|v| -v).collect();
    assert!(
        GOLDEN32[0]
            .2
            .iter()
            .any(|&(i, b)| negated[i].to_bits() != b)
    );
}
