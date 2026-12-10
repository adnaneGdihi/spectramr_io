//! The three Rician noise sites on one input and one set of draws: the registry axis `rician`
//! and the core op `rician_noise` (`degrade::noise`), and the stage `RandomRicianNoise`
//! (`intensity_aug`). The registry axis and the stage compute `sqrt((x + a s)^2 + (b s)^2)` and
//! agree bitwise for every input; the core op computes `sign(x) sqrt((|x| + a s)^2 + (b s)^2)`,
//! which is that kernel on `|x|` times `sign(x)`: equal where `x > 0`, zero at `x = ±0`, negated
//! and shifted where `x < 0`. Each site's σ is its own (p99, std, option), so σ is matched by
//! giving the stage the σ the other site derives.

use super::super::super::core::meta::Meta;
use super::super::super::degrade::{self, Call, Data, DataMut, Draws, Inputs, Pool, Source};
use super::super::super::kernels::math::elementwise::sign;
use super::super::super::kernels::math::reduce::{Ddof, std};
use super::super::super::kernels::select::quantile::{QUANTILE_MAX_ELEMS, quantile_torch_threads};
use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::Subject;
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::intensity_aug::RicianNoise;
use super::tests_replay_cases::{all, image, values};

const SHAPE: [usize; 4] = [1, 1, 10, 20];
const N: usize = 200;
const THETA: f64 = 0.5;

/// A fixed pseudo-normal pair folded to [-3, 3], with a NaN, an infinity and both zeros planted.
fn draws() -> (Vec<f32>, Vec<f32>) {
    let mut s = 0x2545_f491_u32;
    let mut next = || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (s >> 8) as f32 / (1u32 << 24) as f32 * 6.0 - 3.0
    };
    let mut a: Vec<f32> = (0..N).map(|_| next()).collect();
    let mut b: Vec<f32> = (0..N).map(|_| next()).collect();
    (a[7], b[11], a[13], b[13]) = (f32::NAN, f32::INFINITY, 0.0, -0.0);
    (a, b)
}

/// Negatives, both zeros, a subnormal and, with `inf`, both infinities (one of 200, so the p99
/// stays finite).
fn input(inf: bool) -> Vec<f32> {
    let mut x: Vec<f32> = (0..N)
        .map(|i| ((i * 37) % 101) as f32 / 10.0 - 3.0)
        .collect();
    (x[0], x[1], x[2]) = (0.0, -0.0, f32::MIN_POSITIVE / 4.0);
    if inf {
        (x[3], x[4]) = (f32::INFINITY, f32::NEG_INFINITY);
    }
    x
}

fn run_degrade(source: Source, name: &str, x: &[f32], d: &Draws) -> Vec<f32> {
    let call = Call {
        source,
        name,
        shape: SHAPE,
        theta: THETA,
        master_seed: Some(1234),
        threads: 1,
        pool: (source == Source::Core).then_some(Pool::Call),
        chain: &[],
    };
    let mut o = vec![0f32; x.len()];
    let inputs = Inputs::new(vec![]).unwrap();
    degrade::apply(&call, Data::Real(x), DataMut::Real(&mut o), &[], d, &inputs).unwrap();
    o
}

fn given(a: &[f32], b: &[f32], ra: &str, rb: &str) -> Draws {
    Draws::new(vec![(ra.into(), a.to_vec()), (rb.into(), b.to_vec())])
}

/// The stage on `x` with σ `sigma`, its fields replayed as `(a, b)` or drawn from its stream.
fn stage(x: &[f32], fields: Option<(&[f32], &[f32])>, sigma: f32) -> Vec<f32> {
    let a = Array::owned(&SHAPE, x.to_vec()).unwrap();
    let mut s = Subject::new(vec![("input".into(), image(a))]).unwrap();
    let mut cx = ctx(true, 1);
    if let Some((a, b)) = fields {
        let wide = |v: &[f32]| values(&SHAPE, &v.iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
        let mut r = Replay::new(REPLAYABLE);
        let f = Meta::List(vec![Meta::List(vec![wide(a), wide(b)])]);
        r.inject("RandomRicianNoise", "fields", f).unwrap();
        cx.scope.replay = r;
    }
    let st = RicianNoise {
        sigma: f64::from(sigma),
        select: all(),
    };
    st.apply(&mut s, &mut cx).unwrap();
    cx.scope.finish().unwrap();
    s.image("input")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec()
}

/// The registry's σ: `f32(θ 0.3) max(p99, 1e-12)`.
fn registry_sigma(x: &[f32]) -> f32 {
    let p99 = quantile_torch_threads(x, 0.99, QUANTILE_MAX_ELEMS, 1).unwrap();
    (THETA * 0.3) as f32 * p99.max(1e-12)
}

/// The core op's σ: `max(0.3 θ std(x), 0.05 θ)`, the std over the call.
fn core_sigma(x: &[f32]) -> f32 {
    let sd = f64::from(std(x, Ddof::Unbiased, 1).unwrap());
    (0.3 * THETA * sd).max(0.05 * THETA) as f32
}

/// Elements whose bits differ, by the class of `x`: `[x > 0, x = ±0, x < 0, non-finite]`.
fn differ(x: &[f32], p: &[f32], q: &[f32]) -> [usize; 4] {
    let mut n = [0; 4];
    for ((&x, p), q) in x.iter().zip(p).zip(q) {
        if p.to_bits() != q.to_bits() {
            let class = if !x.is_finite() {
                3
            } else if x > 0.0 {
                0
            } else if x == 0.0 {
                1
            } else {
                2
            };
            n[class] += 1;
        }
    }
    n
}

#[test]
fn the_registry_axis_and_the_stage_agree_bitwise() {
    let ((a, b), x) = (draws(), input(true));
    let sigma = registry_sigma(&x);
    assert!(sigma.is_finite() && sigma > 0.0);
    let reg = run_degrade(
        Source::Registry,
        "rician",
        &x,
        &given(&a, &b, "eta1", "eta2"),
    );
    let st = stage(&x, Some((&a, &b)), sigma);
    assert_eq!(differ(&x, &reg, &st), [0; 4]);
}

#[test]
fn the_core_op_is_the_stage_kernel_on_abs_x_times_sign_x() {
    let ((a, b), x) = (draws(), input(false));
    let sigma = core_sigma(&x);
    let core = run_degrade(Source::Core, "rician_noise", &x, &given(&a, &b, "re", "im"));
    let st = stage(&x, Some((&a, &b)), sigma);
    let abs: Vec<f32> = x.iter().map(|v| v.abs()).collect();
    let on_abs = stage(&abs, Some((&a, &b)), sigma);
    let signed: Vec<f32> = x.iter().zip(&on_abs).map(|(&v, &k)| sign(v) * k).collect();
    assert_eq!(differ(&x, &core, &signed), [0; 4]);
    let d = differ(&x, &core, &st);
    assert_eq!(d[0], 0, "x > 0");
    assert!(d[1] > 0 && d[2] > 0, "x <= 0 must differ: {d:?}");
    for (v, y) in x.iter().zip(&core).filter(|(v, _)| **v == 0.0) {
        assert_eq!(y.to_bits(), 0, "x = {v}");
    }
}

/// Run with `--nocapture`: the table reported with the consolidation. Seeded draws differ by
/// stream (the registry's per-sample float32 pair, the stage's float64 counter stream), so only
/// replayed draws compare kernels.
#[test]
fn characterization_table() {
    let (a, b) = draws();
    for (label, x) in [("finite", input(false)), ("with inf", input(true))] {
        let sr = registry_sigma(&x);
        let reg = run_degrade(
            Source::Registry,
            "rician",
            &x,
            &given(&a, &b, "eta1", "eta2"),
        );
        let core = run_degrade(Source::Core, "rician_noise", &x, &given(&a, &b, "re", "im"));
        let st_r = stage(&x, Some((&a, &b)), sr);
        let st_c = stage(&x, Some((&a, &b)), core_sigma(&x));
        eprintln!("[{label}] differing bits [x>0, x=0, x<0, nonfinite]");
        eprintln!(
            "  registry vs stage (sigma_reg): {:?}",
            differ(&x, &reg, &st_r)
        );
        eprintln!(
            "  core vs stage (sigma_core):    {:?}",
            differ(&x, &core, &st_c)
        );
        let seeded = run_degrade(Source::Registry, "rician", &x, &Draws::new(vec![]));
        eprintln!(
            "  registry vs stage, own seeded draws: {:?}",
            differ(&x, &seeded, &stage(&x, None, sr))
        );
    }
}
