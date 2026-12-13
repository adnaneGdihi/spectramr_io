//! The host side of the device draws (`backend/cuda/masks`): the weighted keys, the log they take
//! and pinned values, so a change to the host stream shows here before the device tests compare.

use super::normal64::ln;
use super::stream::Stream;

const SEED: u64 = 0xDEAD_BEEF_1234_5678;
const W: [f64; 7] = [0.5, 0.0, 3.0, 1e-3, 2.0, 0.0, 1.0];

#[test]
fn weighted_keys_are_pinned_and_zero_weights_are_infinite() {
    let mut k = [0.0; 7];
    Stream::from_seed(SEED)
        .weighted_keys_into(3, &W, &mut k)
        .unwrap();
    let bits = [
        4614457069430624113,
        f64::INFINITY.to_bits(),
        4581171824247319777,
        4646146053734128292,
        4602911555230715908,
        f64::INFINITY.to_bits(),
        4603353849633409484,
    ];
    assert_eq!(k.map(f64::to_bits), bits);
}

#[test]
fn the_keys_order_is_the_weighted_sample() {
    let st = Stream::from_seed(SEED);
    let w: Vec<f64> = (0..50)
        .map(|m| if m % 5 == 0 { 0.0 } else { 0.1 + m as f64 })
        .collect();
    let mut k = vec![0.0; 50];
    st.weighted_keys_into(8, &w, &mut k).unwrap();
    let mut by_key: Vec<usize> = (0..50).filter(|&m| w[m] > 0.0).collect();
    by_key.sort_by(|&a, &b| k[a].total_cmp(&k[b]).then(a.cmp(&b)));
    let mut got = [0u64; 12];
    st.sample_weighted_into(8, &w, &mut got).unwrap();
    assert_eq!(got.map(|m| m as usize), by_key[..12]);
}

#[test]
fn keys_need_one_slot_per_weight() {
    let mut k = [0.0; 3];
    assert!(
        Stream::from_seed(1)
            .weighted_keys_into(0, &W, &mut k)
            .is_err()
    );
}

#[test]
fn the_crate_log_is_within_an_ulp_of_the_platform_log() {
    assert_eq!(ln(1.0), 0.0);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..20_000 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let u = ((x >> 11) + 1) as f64 / (1u64 << 53) as f64;
        let (a, b) = (ln(u), u.ln());
        assert!(
            (a.to_bits() as i64 - b.to_bits() as i64).abs() <= 1,
            "{u}: {a} vs {b}"
        );
    }
}

#[test]
fn permutation_and_bounded_draws_are_pinned() {
    let st = Stream::from_seed(SEED);
    let mut p = [0u64; 9];
    st.permutation_into(5, &mut p).unwrap();
    assert_eq!(p, [1, 8, 6, 5, 0, 4, 7, 3, 2]);
    let mut b = [0u64; 4];
    st.fill_below((1 << 63) + 5, 2, &mut b).unwrap();
    assert_eq!(
        b,
        [
            6574287055645999806,
            6548711813342808323,
            7757296859566003259,
            6815545708901345431
        ]
    );
}
