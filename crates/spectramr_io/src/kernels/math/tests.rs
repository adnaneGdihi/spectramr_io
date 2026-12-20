//! Movement kernels against naive references, across the parallel threshold, at 1..7 threads.

use super::super::super::core::scoped_par::PAR_MIN_BYTES;
use super::super::super::core::shape::c_strides;
use super::crop_or_pad::{Plan, target_voxels};
use super::gather::gather_threads;
use super::pad::{PadMode, crop_maps, flip_maps, pad_map, pad_maps};
use super::permute::{permute_map_threads, permute_threads};
use super::stack::stack_threads;

const THREADS: [usize; 5] = [1, 2, 3, 4, 7];

fn ramp(n: usize) -> Vec<u64> {
    (0..n as u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect()
}

/// Naive gather: every output element through the maps, one at a time.
fn naive(src: &[u64], shape: &[usize], maps: &[Vec<isize>], fill: u64) -> Vec<u64> {
    let out: Vec<usize> = maps.iter().map(Vec::len).collect();
    let (st, n) = (c_strides(shape), out.iter().product::<usize>());
    let ost = c_strides(&out);
    (0..n)
        .map(|f| {
            let mut off = 0usize;
            for a in 0..out.len() {
                let v = maps[a][(f / ost[a]) % out[a]];
                if v < 0 {
                    return fill;
                }
                off += v as usize * st[a];
            }
            src[off]
        })
        .collect()
}

fn run(src: &[u64], shape: &[usize], maps: &[Vec<isize>], fill: u64) {
    let want = naive(src, shape, maps, fill);
    for t in THREADS {
        let mut got = vec![0u64; want.len()];
        gather_threads(src, shape, maps, fill, &mut got, t).unwrap();
        assert_eq!(got, want, "shape {shape:?} threads {t}");
    }
}

/// numpy 2.0.2's chunked loops (`_set_reflect_both`, `_set_wrap_both`, `_get_edges`) run on an
/// index array: an oracle independent of the closed form in `pad_map`.
fn numpy_map(n: usize, b: usize, a: usize, mode: PadMode) -> Vec<isize> {
    let mut p: Vec<isize> = vec![-9; b];
    p.extend(0..n as isize);
    p.extend(std::iter::repeat_n(-9, a));
    let edge = mode == PadMode::Edge || (mode != PadMode::Wrap && n == 1);
    if edge {
        return (0..p.len())
            .map(|i| (i as isize - b as isize).clamp(0, n as isize - 1))
            .collect();
    }
    let len = p.len();
    let (mut l, mut r) = (b, a);
    while l > 0 || r > 0 {
        if mode == PadMode::Wrap {
            let period = (len - r - l) / n * n;
            let (mut nl, mut nr) = (0, 0);
            if l > 0 {
                let end = l + period;
                let chunk = p[end - period.min(l)..end].to_vec();
                let at = if l > period {
                    nl = l - period;
                    l - period
                } else {
                    0
                };
                p[at..at + chunk.len()].copy_from_slice(&chunk);
            }
            if r > 0 {
                let s0 = len - r - period;
                let chunk = p[s0..s0 + period.min(r)].to_vec();
                if r > period {
                    nr = r - period;
                }
                p[len - r..len - r + chunk.len()].copy_from_slice(&chunk);
            }
            (l, r) = (nl, nr);
            continue;
        }
        let inc = mode == PadMode::Symmetric;
        let cur = len - r - l;
        let (old, off) = if inc {
            (cur / n * n, 1)
        } else {
            ((cur - 1) / (n - 1) * (n - 1), 0)
        };
        if l > 0 {
            let cl = old.min(l);
            let start = l - off + cl; // slice(start, stop, -1)
            let chunk: Vec<isize> = (0..cl).map(|k| p[start - k]).collect();
            p[l - cl..l].copy_from_slice(&chunk);
            l -= cl;
        }
        if r > 0 {
            let cl = old.min(r);
            let start = len - r + off - 2; // -right_pad + edge_offset - 2
            let chunk: Vec<isize> = (0..cl).map(|k| p[start - k]).collect();
            p[len - r..len - r + cl].copy_from_slice(&chunk);
            r -= cl;
        }
    }
    p
}

#[test]
fn pad_maps_equal_numpys_iterative_loop() {
    for mode in [
        PadMode::Edge,
        PadMode::Reflect,
        PadMode::Symmetric,
        PadMode::Wrap,
    ] {
        for n in 1..8 {
            for b in 0..20 {
                for a in [0, 1, 2, 5, 13, 19] {
                    let got = pad_map(n, b, a, mode, 0).unwrap();
                    assert_eq!(got, numpy_map(n, b, a, mode), "{mode:?} n={n} b={b} a={a}");
                }
            }
        }
    }
}

#[test]
fn every_pad_mode_crop_and_flip_match_the_naive_gather() {
    let shape = [2, 7, 5, 3];
    let src = ramp(shape.iter().product());
    for mode in [
        PadMode::Constant,
        PadMode::Edge,
        PadMode::Reflect,
        PadMode::Symmetric,
        PadMode::Wrap,
    ] {
        run(
            &src,
            &shape,
            &pad_maps(&shape, &[(0, 0), (3, 9), (0, 4), (6, 1)], mode).unwrap(),
            7,
        );
    }
    run(
        &src,
        &shape,
        &crop_maps(&shape, &[1, 2, 0, 1], &[1, 4, 5, 1]).unwrap(),
        0,
    );
    for axes in [vec![], vec![3], vec![1, 3], vec![0, 1, 2, 3]] {
        run(&src, &shape, &flip_maps(&shape, &axes).unwrap(), 0);
    }
}

#[test]
fn gather_is_thread_count_independent_above_the_parallel_threshold() {
    let shape = [3, 61, 47, 29]; // 1.9 MiB of u64, odd sizes so runs split unevenly
    assert!(shape.iter().product::<usize>() * 8 > PAR_MIN_BYTES);
    let src = ramp(shape.iter().product());
    run(
        &src,
        &shape,
        &pad_maps(&shape, &[(0, 0), (5, 4), (3, 0), (1, 2)], PadMode::Reflect).unwrap(),
        0,
    );
    run(&src, &shape, &flip_maps(&shape, &[1, 3]).unwrap(), 0);
    let plan = Plan::centred([61, 47, 29], [40, 64, 29], false, false).unwrap();
    run(&src, &shape, &plan.maps(&shape, PadMode::Edge).unwrap(), 0);
}

#[test]
fn crop_or_pad_puts_the_odd_voxel_first_for_crop_and_pad() {
    let p = Plan::centred([5, 8, 4], [8, 5, 4], false, false).unwrap();
    assert_eq!(p.padding, Some([(2, 1), (0, 0), (0, 0)]));
    assert_eq!(p.cropping, Some([(0, 0), (2, 1), (0, 0)]));
    assert_eq!(p.out_shape([5, 8, 4]).unwrap(), [8, 5, 4]);
    let only = Plan::centred([5, 8, 4], [8, 5, 4], true, false).unwrap();
    assert_eq!(
        (only.padding, only.out_shape([5, 8, 4]).unwrap()),
        (None, [5, 5, 4])
    );
    let r = p.with_crop_start([0, 3, 0]).unwrap();
    assert_eq!(r.cropping, Some([(0, 0), (3, 0), (0, 0)]));
    assert!(p.with_crop_start([0, 4, 0]).is_err());
    assert!(Plan::centred([5, 8, 4], [8, 5, 4], true, true).is_err());
    let t = |v, u, s| target_voxels(v, u, s, [9, 9, 9]);
    assert_eq!(
        t([Some(10.0), None, Some(2.5)], "mm", [4.0, 1.0, 1.0]).unwrap(),
        [2, 9, 2]
    );
    assert_eq!(
        t([Some(1.0), None, None], "cm", [4.0, 1.0, 1.0]).unwrap(),
        [2, 9, 9]
    );
    assert!(t([Some(1.0), None, None], "mm", [4.0, 1.0, 1.0]).is_err()); // rounds to 0
    assert!(t([Some(1.5), None, None], "voxels", [1.0; 3]).is_err());
}

#[test]
fn permute_matches_naive_for_every_4d_permutation() {
    let perms: Vec<[usize; 4]> = (0..24)
        .map(|mut k| {
            let mut left = vec![0, 1, 2, 3];
            let mut p = [0; 4];
            for (i, f) in [6, 2, 1, 1].iter().enumerate() {
                p[i] = left.remove(k / f);
                k %= f;
            }
            p
        })
        .collect();
    for shape in [
        [2usize, 37, 1, 45],
        [3, 70, 66, 1],
        [1, 5, 6, 7],
        [64, 40, 33, 2],
        [2, 36, 64, 64],
    ] {
        let src = ramp(shape.iter().product());
        let st = c_strides(&shape);
        for p in &perms {
            let out: Vec<usize> = p.iter().map(|&a| shape[a]).collect();
            let ost = c_strides(&out);
            let want: Vec<u64> = (0..src.len())
                .map(|f| {
                    src[(0..4)
                        .map(|a| ((f / ost[a]) % out[a]) * st[p[a]])
                        .sum::<usize>()]
                })
                .collect();
            for t in THREADS {
                let mut got = vec![0; src.len()];
                permute_threads(&src, &shape, p, &mut got, t).unwrap();
                assert_eq!(got, want, "{shape:?} {p:?} t={t}");
                let cast = |v: u64| (v >> 40) as f32;
                let mut mapped = vec![0f32; src.len()];
                permute_map_threads(&src, &shape, p, &mut mapped, cast, t).unwrap();
                let want_mapped: Vec<f32> = want.iter().map(|&v| cast(v)).collect();
                assert_eq!(mapped, want_mapped, "mapped {shape:?} {p:?} t={t}");
            }
        }
    }
}

#[test]
fn stack_is_ordered_and_thread_count_independent() {
    let items: Vec<Vec<u64>> = (0..9)
        .map(|k| ramp(40_000).iter().map(|v| v ^ k).collect())
        .collect();
    let refs: Vec<&[u64]> = items.iter().map(Vec::as_slice).collect();
    let want: Vec<u64> = items.concat();
    for t in THREADS {
        let mut got = vec![0; want.len()];
        stack_threads(&refs, &mut got, t).unwrap();
        assert_eq!(got, want);
    }
}

#[test]
fn bad_shapes_and_arguments_raise_instead_of_panicking() {
    let src = ramp(24);
    let mut dst = vec![0; 24];
    let huge = [usize::MAX, 2];
    assert!(gather_threads(&src, &huge, &[vec![0], vec![0]], 0, &mut dst[..1], 1).is_err());
    assert!(crop_maps(&[4, 6], &[3, 0], &[2, 6]).is_err()); // past the end
    assert!(crop_maps(&[4, 6], &[usize::MAX, 0], &[2, 6]).is_err()); // overflow
    assert!(pad_map(0, 1, 0, PadMode::Reflect, 0).is_err()); // numpy: can't extend empty axis
    assert!(pad_map(0, 1, 0, PadMode::Constant, 0).is_ok());
    assert!(pad_map(3, usize::MAX, 1, PadMode::Edge, 0).is_err());
    assert!(PadMode::parse("linear_ramp").is_err() && PadMode::parse("bogus").is_err());
    assert_eq!(PadMode::parse("median").unwrap(), PadMode::Median);
    assert!(flip_maps(&[2, 3], &[1, 1]).is_err() && flip_maps(&[2, 3], &[2]).is_err());
    assert!(permute_threads(&src, &[2, 3, 4], &[0, 0, 1], &mut dst, 1).is_err());
    assert!(permute_threads(&src, &[2, 3, 5], &[0, 1, 2], &mut dst, 1).is_err());
    let maps = vec![vec![0, 5], vec![0]]; // index 5 outside a 4-long axis
    assert!(gather_threads(&src, &[4, 6], &maps, 0, &mut dst[..2], 1).is_err());
    let (a, b) = (vec![0u64; 3], vec![0u64; 4]);
    assert!(stack_threads(&[a.as_slice(), b.as_slice()], &mut dst[..7], 1).is_err());
    assert!(stack_threads::<u64>(&[], &mut [], 1).is_err());
    assert!(Plan::default().maps(&[2, 3, 4], PadMode::Edge).is_err());
}
