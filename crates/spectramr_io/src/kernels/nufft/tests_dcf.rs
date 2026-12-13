use super::dcf::{Prefixes, pipe_dcf_into, pipe_dcf_prefixes_into};
use super::plan::{Geometry, Plan};
use super::tests::traj;

fn plan(m: usize, seed: u64) -> (Plan, Vec<f32>, Vec<f32>) {
    let (k0, k1) = traj(m, seed);
    let p = Plan::new(Geometry::owner_default(24, 20).unwrap(), &k0, &k1, 1).unwrap();
    (p, k0, k1)
}

fn prefixes(lens: &[usize], normalise: bool, threads: usize) -> Prefixes<'_> {
    Prefixes {
        lens,
        iterations: 6,
        normalise,
        threads,
    }
}

#[test]
fn a_prefix_row_is_the_dcf_of_that_prefix_alone() {
    let (p, k0, k1) = plan(900, 3);
    let lens = [900usize, 600, 137];
    let mut out = vec![9f32; lens.len() * 900];
    pipe_dcf_prefixes_into(&p, &k0, &k1, &prefixes(&lens, false, 1), &mut out).unwrap();
    for (row, &len) in out.chunks(900).zip(&lens) {
        let (a, b) = (&k0[..len], &k1[..len]);
        let q = Plan::new(Geometry::owner_default(24, 20).unwrap(), a, b, 1).unwrap();
        let mut want = vec![0f32; len];
        pipe_dcf_into(&q, a, b, 6, &mut want).unwrap();
        assert_eq!(row[..len], want[..]);
        assert!(row[len..].iter().all(|&v| v == 0.0));
    }
}

#[test]
fn normalised_rows_have_unit_mean_and_threads_do_not_change_bytes() {
    let (p, k0, k1) = plan(700, 4);
    let lens = [700usize, 350, 175, 90, 45];
    let mut one = vec![0f32; lens.len() * 700];
    let mut four = one.clone();
    pipe_dcf_prefixes_into(&p, &k0, &k1, &prefixes(&lens, true, 1), &mut one).unwrap();
    pipe_dcf_prefixes_into(&p, &k0, &k1, &prefixes(&lens, true, 4), &mut four).unwrap();
    assert_eq!(one, four);
    for (row, &len) in one.chunks(700).zip(&lens) {
        let mean = row[..len].iter().map(|&v| f64::from(v)).sum::<f64>() / len as f64;
        assert!((mean - 1.0).abs() < 1e-5, "mean {mean}");
    }
}

#[test]
fn bad_prefix_lengths_and_sizes_are_refused() {
    let (p, k0, k1) = plan(100, 5);
    for lens in [[0usize], [101]] {
        let mut out = vec![0f32; 100];
        assert!(pipe_dcf_prefixes_into(&p, &k0, &k1, &prefixes(&lens, true, 1), &mut out).is_err());
    }
    let mut short = vec![0f32; 99];
    assert!(pipe_dcf_prefixes_into(&p, &k0, &k1, &prefixes(&[50], true, 1), &mut short).is_err());
    let mut out = vec![0f32; 100];
    assert!(
        pipe_dcf_prefixes_into(&p, &k0[..99], &k1, &prefixes(&[50], true, 1), &mut out).is_err()
    );
}
