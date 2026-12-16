//! The row walk and the fixed-size box copy against the per-run walk they replace, which stays
//! here as the definition: same runs in the same order, and the same bytes in the output.

use super::hdf5::Result;
use super::hdf5_runs::{copy_box, run_axis, runs, strides};

/// The reader's per-run walk before the row walk, verbatim: one offset computation and one
/// call per contiguous run.
fn runs_reference(
    ss: &[u64],
    so: &[u64],
    ds: &[u64],
    dof: &[u64],
    ext: &[u64],
    mut f: impl FnMut(u64, u64, u64) -> Result<()>,
) -> Result<()> {
    if ext.is_empty() {
        return f(0, 0, 1);
    }
    if ext.contains(&0) {
        return Ok(());
    }
    let (sst, dst) = (strides(ss), strides(ds));
    let d = run_axis(ss, ds, ext);
    let run: u64 = ext[d..].iter().product();
    let mut idx = vec![0u64; d];
    loop {
        let (mut s, mut t) = (so[d] * sst[d], dof[d] * dst[d]);
        for k in 0..d {
            s += (so[k] + idx[k]) * sst[k];
            t += (dof[k] + idx[k]) * dst[k];
        }
        f(s, t, run)?;
        let mut k = d;
        loop {
            if k == 0 {
                return Ok(());
            }
            k -= 1;
            idx[k] += 1;
            if idx[k] < ext[k] {
                break;
            }
            idx[k] = 0;
        }
    }
}

struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n.max(1)
    }
}

/// A box inside a source array and its place in a destination array, both of rank `rank`.
type Case = (Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>, Vec<u64>);

fn case(g: &mut Lcg, rank: usize) -> Case {
    let (mut ss, mut so, mut ds, mut dof, mut ext) = (vec![], vec![], vec![], vec![], vec![]);
    for _ in 0..rank {
        let e = g.below(5);
        let (sp, dp) = (g.below(3), g.below(3));
        let (sq, dq) = (g.below(3), g.below(3));
        ext.push(e);
        so.push(sp);
        dof.push(dp);
        ss.push(sp + e + sq);
        ds.push(dp + e + dq);
    }
    (ss, so, ds, dof, ext)
}

fn walk(c: &Case, reference: bool) -> Vec<(u64, u64, u64)> {
    let (ss, so, ds, dof, ext) = c;
    let mut v = vec![];
    let f = |s, t, n| {
        v.push((s, t, n));
        Ok(())
    };
    if reference {
        runs_reference(ss, so, ds, dof, ext, f).unwrap();
    } else {
        runs(ss, so, ds, dof, ext, f).unwrap();
    }
    v
}

#[test]
fn the_row_walk_yields_the_per_run_walks_runs_in_order() {
    let mut g = Lcg(11);
    for rank in 0..=5 {
        for _ in 0..400 {
            let c = case(&mut g, rank);
            assert_eq!(walk(&c, false), walk(&c, true), "case {c:?}");
        }
    }
}

#[test]
fn the_box_copy_moves_the_per_run_copys_bytes_for_every_element_size() {
    let mut g = Lcg(5);
    for es in [1usize, 2, 3, 4, 8, 16] {
        for rank in 0..=5 {
            for _ in 0..200 {
                let c = case(&mut g, rank);
                let (ss, so, ds, dof, ext) = &c;
                let n = |s: &[u64]| s.iter().product::<u64>() as usize * es;
                let src: Vec<u8> = (0..n(ss)).map(|i| (i * 7 + 3) as u8).collect();
                let (mut got, mut want) = (vec![0xA5u8; n(ds)], vec![0xA5u8; n(ds)]);
                copy_box(&src, &mut got, es, (ss, so), (ds, dof), ext).unwrap();
                runs_reference(ss, so, ds, dof, ext, |s, t, k| {
                    let (s, t, k) = (s as usize * es, t as usize * es, k as usize * es);
                    want[t..t + k].copy_from_slice(&src[s..s + k]);
                    Ok(())
                })
                .unwrap();
                assert_eq!(got, want, "es {es} case {c:?}");
            }
        }
    }
}

/// Planted: a walk that drops the row step (every row's runs at the row's first offset) differs
/// from the definition, so the comparison above can see a wrong step.
#[test]
fn planted_a_wrong_row_step_differs_from_the_definition() {
    let c: Case = (
        vec![3, 5, 2],
        vec![0; 3],
        vec![3, 5, 2],
        vec![0; 3],
        vec![3, 4, 2],
    );
    let (ss, so, ds, dof, ext) = &c;
    let mut bad = vec![];
    super::hdf5_runs::rows(ss, so, ds, dof, ext, |w| {
        (0..w.rows).for_each(|_| bad.push((w.s, w.t, w.len)));
        Ok(())
    })
    .unwrap();
    assert_ne!(bad, walk(&c, true));
}
