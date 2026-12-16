//! `Pool`: required by, and only read by, the core ops that pool a statistic; `Sample` gives each
//! sample the statistic of that sample alone, at every thread count.

use super::super::core::error::Error;
use super::*;

const POOLED: [&str; 3] = ["gaussian_noise", "rician_noise", "contrast"];

fn call(name: &str, shape: [usize; 4], pool: Option<Pool>, threads: usize) -> Call<'_> {
    Call {
        source: Source::Core,
        name,
        shape,
        theta: 0.6,
        master_seed: Some(5),
        threads,
        pool,
        chain: &[],
    }
}

fn data(n: usize, b: usize) -> Vec<f32> {
    // Two samples with very different spreads, so a pooled and a per-sample statistic differ.
    (0..n)
        .map(|i| ((i * 7 % 13) as f32 - 6.0) * if i < n / b { 0.1 } else { 5.0 })
        .collect()
}

/// The owner's draws for `name` on `b` samples of `n`, cut to sample `s` when given.
fn draws(name: &str, b: usize, n: usize, s: Option<usize>) -> Draws {
    let field = |k: usize| -> Vec<f32> {
        let all: Vec<f32> = (0..b * n)
            .map(|i| ((i * 31 + k) % 17) as f32 * 0.1 - 0.8)
            .collect();
        match s {
            Some(s) => all[s * n..(s + 1) * n].to_vec(),
            None => all,
        }
    };
    if name == "contrast" {
        Draws::new(vec![("rand".into(), vec![0.9])])
    } else if name == "gaussian_noise" {
        Draws::new(vec![("re".into(), field(0))]) // a real input draws one field
    } else {
        Draws::new(vec![("re".into(), field(0)), ("im".into(), field(5))])
    }
}

#[test]
fn a_per_sample_statistic_is_that_samples_own() {
    let (b, shape, n) = (2, [2, 1, 6, 5], 30);
    let x = data(b * n, b);
    for name in POOLED {
        let mut batch = vec![0f32; b * n];
        let d = draws(name, b, n, None);
        apply(
            &call(name, shape, Some(Pool::Sample), 3),
            Data::Real(&x),
            DataMut::Real(&mut batch),
            &[],
            &d,
            &Inputs::default(),
        )
        .unwrap();
        for s in 0..b {
            let mut one = vec![0f32; n];
            let d = draws(name, b, n, Some(s));
            let c = call(name, [1, 1, 6, 5], Some(Pool::Call), 1);
            apply(
                &c,
                Data::Real(&x[s * n..(s + 1) * n]),
                DataMut::Real(&mut one),
                &[],
                &d,
                &Inputs::default(),
            )
            .unwrap();
            assert_eq!(&batch[s * n..(s + 1) * n], &one[..], "{name} sample {s}");
        }
        let mut pooled = vec![0f32; b * n];
        apply(
            &call(name, shape, Some(Pool::Call), 1),
            Data::Real(&x),
            DataMut::Real(&mut pooled),
            &[],
            &d,
            &Inputs::default(),
        )
        .unwrap();
        assert_ne!(
            batch, pooled,
            "{name}: the two pools should differ on this input"
        );
        for t in [1, 2, 7] {
            let mut again = vec![0f32; b * n];
            apply(
                &call(name, shape, Some(Pool::Sample), t),
                Data::Real(&x),
                DataMut::Real(&mut again),
                &[],
                &d,
                &Inputs::default(),
            )
            .unwrap();
            assert_eq!(again, batch, "{name} threads {t}");
        }
    }
}

#[test]
fn pool_is_required_where_read_and_refused_elsewhere() {
    let x = data(30, 1);
    let mut o = vec![0f32; 30];
    let shape = [1, 1, 6, 5];
    let d = Draws::default();
    let r = apply(
        &call("contrast", shape, None, 1),
        Data::Real(&x),
        DataMut::Real(&mut o),
        &[],
        &d,
        &Inputs::default(),
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("pools a statistic")));
    let r = apply(
        &call("gamma", shape, Some(Pool::Call), 1),
        Data::Real(&x),
        DataMut::Real(&mut o),
        &[],
        &d,
        &Inputs::default(),
    );
    assert!(matches!(r, Err(Error::Value(m)) if m.contains("pools no statistic")));
    assert!(pooled(Source::Core, "gaussian_noise").unwrap());
    assert!(!pooled(Source::Registry, "rician").unwrap());
}
