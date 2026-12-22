//! Stream layout, purity in the draw index, and independence of names, scopes and kinds.

use super::super::kernels::philox::philox4x32_10;
use super::draw::{D_BELOW, Sub};
use super::seed::Item;
use super::stream::{D_F32, D_F64, D_NORMAL_F32, D_U32, D_U64, Stream};

fn s(seed: u64) -> Stream {
    Stream::from_seed(seed)
}

#[test]
fn draws_follow_the_documented_counter_layout() {
    let seed = 0x0123_4567_89ab_cdef_u64;
    let key = [seed as u32, (seed >> 32) as u32];
    let mut u = [0u32; 9];
    s(seed).fill_u32(5, &mut u).unwrap();
    for (k, &v) in u.iter().enumerate() {
        let i = 5 + k as u64;
        let w = philox4x32_10([(i / 4) as u32, 0, D_U32, 0], key);
        assert_eq!(v, w[(i % 4) as usize]);
    }
    let mut x = [0u64; 3];
    s(seed).fill_u64(1, &mut x).unwrap();
    let w = philox4x32_10([1, 0, D_U64, 0], key);
    assert_eq!(x[1], (u64::from(w[0]) << 32) | u64::from(w[1]));
    let mut f = [0f64; 1];
    s(seed).fill_uniform_f64(0, &mut f).unwrap();
    let w = philox4x32_10([0, 0, D_F64, 0], key);
    let bits = ((u64::from(w[0]) << 32) | u64::from(w[1])) >> 11;
    assert_eq!(f[0], bits as f64 / (1u64 << 53) as f64);
    // The batched uniform is the documented draw at every alignment and length.
    for (at, len) in [
        (0u64, 256usize),
        (1, 255),
        (2, 770),
        (3, 3),
        (5, 1),
        ((1 << 34) - 6, 600),
    ] {
        let mut f = vec![0f32; len];
        s(seed).fill_uniform_f32(at, &mut f).unwrap();
        for (k, v) in f.iter().enumerate() {
            let i = at + k as u64;
            let b = i / 4;
            let w = philox4x32_10([b as u32, (b >> 32) as u32, D_F32, 0], key);
            let want = (w[(i % 4) as usize] >> 8) as f32 / (1u32 << 24) as f32;
            assert_eq!(v.to_bits(), want.to_bits(), "draw {i}");
        }
    }
    // A draw index above 2^32 lands in the high counter word.
    let mut hi = [0u32; 1];
    s(seed).fill_u32(4 << 32, &mut hi).unwrap();
    assert_eq!(hi[0], philox4x32_10([0, 1, D_U32, 0], key)[0]);
    let mut sub = Sub::new(s(seed), D_BELOW, 9);
    let w = philox4x32_10([9, 0, D_BELOW, 0], key);
    assert_eq!(sub.next_u64(), (u64::from(w[0]) << 32) | u64::from(w[1]));
}

/// Every bulk kind: one fill of [0, n) equals the same range filled in uneven chunks.
#[test]
fn chunked_fill_equals_single_fill() {
    let st = s(77);
    let cuts = [0usize, 1, 2, 7, 64, 65, 300, 301, 1000];
    macro_rules! check {
        ($t:ty, $fill:ident) => {{
            let mut whole = vec![<$t>::default(); 1000];
            st.$fill(0, &mut whole).unwrap();
            let mut parts = vec![<$t>::default(); 1000];
            for w in cuts.windows(2) {
                st.$fill(w[0] as u64, &mut parts[w[0]..w[1]]).unwrap();
            }
            assert!(
                whole
                    .iter()
                    .zip(&parts)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }};
    }
    check!(f32, fill_uniform_f32);
    check!(f64, fill_uniform_f64);
    check!(f32, fill_normal_f32);
    check!(f64, fill_normal_f64);
    let mut whole = vec![0u64; 1000];
    st.fill_below(1_000_003, 0, &mut whole).unwrap();
    let mut parts = vec![0u64; 1000];
    for w in cuts.windows(2) {
        st.fill_below(1_000_003, w[0] as u64, &mut parts[w[0]..w[1]])
            .unwrap();
    }
    assert_eq!(whole, parts);
    let (mut a, mut b) = ([0u32; 13], [0u32; 13]);
    st.fill_u32(3, &mut a).unwrap();
    st.fill_u32(3, &mut b[..6]).unwrap();
    st.fill_u32(9, &mut b[6..]).unwrap();
    assert_eq!(a, b);
}

const F32_NORMAL_HEAD: [u32; 6] = [
    1036247349, 1065313461, 3207860594, 3204189055, 3208426159, 1069635389,
];

/// Draw `i` of the f32 normal by its documented layout, through libm in float64.
fn f32_normal_reference(seed: u64, i: u64) -> f64 {
    let key = [seed as u32, (seed >> 32) as u32];
    let b = i / 4;
    let w = philox4x32_10([b as u32, (b >> 32) as u32, D_NORMAL_F32, 0], key);
    let p = ((i % 4) / 2) as usize;
    let u1 = f64::from((w[2 * p] >> 8) + 1) / f64::from(1u32 << 24);
    let u2 = f64::from(w[2 * p + 1] >> 8) / f64::from(1u32 << 24);
    let (sin, cos) = (std::f64::consts::TAU * u2).sin_cos();
    (-2.0 * u1.ln()).sqrt() * if i.is_multiple_of(2) { cos } else { sin }
}

#[test]
fn f32_normal_follows_its_layout_within_its_polynomials() {
    let mut z = vec![0f32; 100_003];
    s(5).fill_normal_f32(11, &mut z).unwrap();
    let worst = z.iter().enumerate().fold(0f64, |w, (k, &v)| {
        let r = f32_normal_reference(s(5).seed(), 11 + k as u64);
        w.max((f64::from(v) - r).abs() / r.abs().max(1.0))
    });
    assert!(worst < 2e-6, "worst error {worst}");
    // Pinned so the layout and the polynomials cannot drift (the same bits on every CPU).
    let mut head = [0f32; 6];
    s(5).fill_normal_f32(0, &mut head).unwrap();
    assert_eq!(head.map(f32::to_bits), F32_NORMAL_HEAD);
}

fn corr(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    cov / (va * vb).sqrt()
}

#[test]
fn names_scopes_and_kinds_give_uncorrelated_streams() {
    let n = 100_000;
    let streams = [
        Stream::new(Item::Int(42), "noise", &[Item::Int(0)]).unwrap(),
        Stream::new(Item::Int(42), "noise", &[Item::Int(1)]).unwrap(),
        Stream::new(Item::Int(42), "mask", &[Item::Int(0)]).unwrap(),
        Stream::new(Item::Int(43), "noise", &[Item::Int(0)]).unwrap(),
    ];
    let draws: Vec<Vec<f64>> = streams
        .iter()
        .map(|st| {
            let mut v = vec![0.0; n];
            st.fill_uniform_f64(0, &mut v).unwrap();
            v
        })
        .collect();
    let bound = 5.0 / (n as f64).sqrt();
    for i in 0..draws.len() {
        for j in i + 1..draws.len() {
            assert_ne!(streams[i].seed(), streams[j].seed());
            let r = corr(&draws[i], &draws[j]);
            assert!(r.abs() < bound, "streams {i},{j}: r = {r}");
        }
    }
    // Two kinds of one stream read different domains.
    let mut g = vec![0.0; n];
    streams[0].fill_normal_f64(0, &mut g).unwrap();
    assert!(corr(&draws[0], &g).abs() < bound);
}

#[test]
fn bad_arguments_are_errors_not_panics() {
    let st = s(1);
    assert!(st.fill_below(0, 0, &mut [0; 4]).is_err());
    assert!(st.fill_u32(u64::MAX - 1, &mut [0; 4]).is_err());
    assert!(st.fill_u32(u64::MAX - 4, &mut [0; 4]).is_ok());
    let mut out = [0u64; 3];
    assert!(
        st.sample_weighted_into(0, &[1.0, 0.0, 2.0], &mut out)
            .is_err()
    );
    assert!(
        st.sample_weighted_into(0, &[1.0, -1.0, 2.0], &mut out)
            .is_err()
    );
    assert!(
        st.sample_weighted_into(0, &[1.0, f64::NAN, 2.0], &mut out)
            .is_err()
    );
    assert!(
        st.sample_weighted_into(0, &[1.0, 1.0, 2.0], &mut out)
            .is_ok()
    );
    assert!(st.sample_weighted_into(0, &[], &mut []).is_ok());
    assert!(st.permutation_into(0, &mut []).is_ok());
}

#[test]
fn permutation_is_a_permutation_and_pure_in_its_index() {
    let st = s(3);
    let (mut a, mut b) = (vec![0u64; 257], vec![0u64; 257]);
    st.permutation_into(17, &mut a).unwrap();
    st.permutation_into(17, &mut b).unwrap();
    assert_eq!(a, b);
    let mut sorted = a.clone();
    sorted.sort_unstable();
    assert!(sorted.iter().enumerate().all(|(i, &v)| v == i as u64));
    st.permutation_into(18, &mut b).unwrap();
    assert_ne!(a, b);
}
