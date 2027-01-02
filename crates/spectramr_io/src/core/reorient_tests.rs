use super::*;

const PERMS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// Index axis `a` runs along world axis `w[a]` (sign `s[a]`), voxel sizes 1.5 / 2 / 2.5.
fn affine(w: [usize; 3], flips: [bool; 3]) -> Affine {
    let zoom = [1.5, 2.0, 2.5];
    let mut a = [[0.0; 4]; 4];
    for k in 0..3 {
        a[w[k]][k] = if flips[k] { -zoom[k] } else { zoom[k] };
        a[k][3] = 10.0 + k as f64;
    }
    a[3][3] = 1.0;
    a
}

fn mul(a: &Affine, p: [f64; 3]) -> [f64; 3] {
    let mut o = [0.0; 3];
    for (i, v) in o.iter_mut().enumerate() {
        *v = a[i][0] * p[0] + a[i][1] * p[1] + a[i][2] * p[2] + a[i][3];
    }
    o
}

/// Every output voxel holds the input voxel at the same world point of the new affine.
fn lands_in_world(g: &Gather, shape: [usize; 3], aff: &Affine, new: &Affine) -> bool {
    let src: Vec<u32> = (0..g.len() as u32).collect();
    let mut dst = vec![0u32; src.len()];
    let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
    let mut out = bytes(&dst);
    reorient_into(g, 4, &bytes(&src), &mut out, 1).unwrap();
    for (d, c) in dst.iter_mut().zip(out.as_chunks::<4>().0) {
        *d = u32::from_ne_bytes(*c);
    }
    let [n0, n1, n2] = g.dims;
    let mut ok = true;
    for (idx, &v) in dst.iter().enumerate() {
        let (b, r) = (idx / (n0 * n1 * n2), idx % (n0 * n1 * n2));
        let (i, j, k) = (r / (n1 * n2), (r / n2) % n1, r % n2);
        let v = v as usize;
        ok &= v / g.vol == b;
        let r = v % g.vol;
        let p = [
            r / (shape[1] * shape[2]),
            (r / shape[2]) % shape[1],
            r % shape[2],
        ];
        let (x, y) = (
            mul(aff, p.map(|c| c as f64)),
            mul(new, [i, j, k].map(|c| c as f64)),
        );
        ok &= x.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-9);
    }
    ok
}

#[test]
fn all_48_orientations_land_every_voxel_at_its_world_point() {
    let shape = [3, 4, 5];
    for w in PERMS {
        for bits in 0..8 {
            let flips = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let aff = affine(w, flips);
            let (g, new) = plan(&aff, 2, shape).unwrap();
            assert!(lands_in_world(&g, shape, &aff, &new), "{w:?} {flips:?}");
            let axes = orientation::axcodes(&new).unwrap();
            assert_eq!(axes, ['R', 'A', 'S'], "{w:?} {flips:?}");
        }
    }
}

/// Whether a planted gather is caught: a wrong landing, or a panic from the bounds-checked read.
fn caught(g: &Gather, shape: [usize; 3], aff: &Affine, new: &Affine) -> bool {
    std::panic::catch_unwind(|| !lands_in_world(g, shape, aff, new)).unwrap_or(true)
}

#[test]
fn a_planted_wrong_flip_or_off_by_one_base_is_caught() {
    let shape = [3, 4, 5];
    let aff = affine([1, 0, 2], [true, false, true]);
    let (g, new) = plan(&aff, 1, shape).unwrap();
    assert!(lands_in_world(&g, shape, &aff, &new));
    let wrong_flip = Gather {
        strides: [g.strides[0], -g.strides[1], g.strides[2]],
        base: g.base + (g.dims[1] as isize - 1) * g.strides[1].abs(),
        ..g
    };
    assert!(caught(&wrong_flip, shape, &aff, &new));
    let off_by_one = Gather {
        base: g.base - 1,
        ..g
    };
    assert!(caught(&off_by_one, shape, &aff, &new));
}

#[test]
fn every_element_width_moves_bytes_exactly() {
    let shape = [2, 3, 4];
    let g = Gather::new(3, shape, [2, 0, 1], [true, false, true]).unwrap();
    for elem in [1usize, 2, 4, 8, 16] {
        let src: Vec<u8> = (0..g.len() * elem).map(|i| (i * 7 + 3) as u8).collect();
        let mut dst = vec![0u8; src.len()];
        reorient_into(&g, elem, &src, &mut dst, 4).unwrap();
        let [n0, n1, n2] = g.dims;
        for o in 0..g.len() {
            let (b, r) = (o / (n0 * n1 * n2), o % (n0 * n1 * n2));
            let (i, j, k) = (r / (n1 * n2), (r / n2) % n1, r % n2);
            let at = b as isize * g.vol as isize
                + g.base
                + i as isize * g.strides[0]
                + j as isize * g.strides[1]
                + k as isize * g.strides[2];
            let at = at as usize * elem;
            assert_eq!(
                dst[o * elem..(o + 1) * elem],
                src[at..at + elem],
                "elem {elem}"
            );
        }
    }
}

#[test]
fn threads_do_not_change_a_byte() {
    let g = Gather::new(2, [33, 17, 9], [1, 2, 0], [false, true, true]).unwrap();
    let src: Vec<u8> = (0..g.len() * 8).map(|i| (i % 251) as u8).collect();
    let (mut one, mut many) = (vec![0u8; src.len()], vec![0u8; src.len()]);
    reorient_into(&g, 8, &src, &mut one, 1).unwrap();
    // below the parallel threshold a call runs inline, so force the split with a big batch
    let big = Gather::new(40, [33, 17, 9], [1, 2, 0], [false, true, true]).unwrap();
    let bsrc: Vec<u8> = (0..big.len() * 8).map(|i| (i % 249) as u8).collect();
    let (mut b1, mut b8) = (vec![0u8; bsrc.len()], vec![0u8; bsrc.len()]);
    reorient_into(&big, 8, &bsrc, &mut b1, 1).unwrap();
    reorient_into(&big, 8, &bsrc, &mut b8, 8).unwrap();
    reorient_into(&g, 8, &src, &mut many, 8).unwrap();
    assert!(one == many && b1 == b8);
}

#[test]
fn refusals_name_the_problem() {
    let g = Gather::new(1, [2, 2, 2], [0, 1, 2], [false; 3]).unwrap();
    let mut out = vec![0u8; 8 * 4];
    assert!(reorient_into(&g, 3, &[0; 24], &mut [0; 24], 1).is_err());
    assert!(reorient_into(&g, 4, &[0; 31], &mut out, 1).is_err());
    assert!(Gather::new(1, [2, 2, 2], [0, 0, 2], [false; 3]).is_err());
    assert!(Gather::new(1, [2, 2, 2], [0, 1, 3], [false; 3]).is_err());
    let empty = Gather::new(2, [0, 3, 3], [2, 1, 0], [true; 3]).unwrap();
    assert!(empty.is_empty() && reorient_into(&empty, 4, &[], &mut [], 2).is_ok());
}

/// Extents past one block, every orientation, and thread counts that split inside a tile group.
#[test]
fn blocked_gathers_match_the_element_formula() {
    let shape = [67, 70, 69];
    for perm in PERMS {
        for bits in 0..8 {
            let flips = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let g = Gather::new(2, shape, perm, flips).unwrap();
            let src: Vec<u8> = (0..g.len() * 4).map(|i| (i % 251) as u8).collect();
            let [n0, n1, n2] = g.dims;
            let want: Vec<u8> = (0..g.len())
                .flat_map(|o| {
                    let (b, r) = (o / (n0 * n1 * n2), o % (n0 * n1 * n2));
                    let (i, j, k) = (r / (n1 * n2), (r / n2) % n1, r % n2);
                    let at = b as isize * g.vol as isize
                        + g.base
                        + i as isize * g.strides[0]
                        + j as isize * g.strides[1]
                        + k as isize * g.strides[2];
                    src[at as usize * 4..at as usize * 4 + 4].to_vec()
                })
                .collect();
            for threads in [1, 3, 8] {
                let mut dst = vec![0u8; src.len()];
                reorient_into(&g, 4, &src, &mut dst, threads).unwrap();
                assert!(dst == want, "{perm:?} {flips:?} {threads} threads");
            }
        }
    }
}
