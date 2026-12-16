//! The cached partial sums of [`Field::map`] against the uncached separable sum, bitwise.

use super::super::grid::{Grid, itk_floor};
use super::*;

/// `Field::map` with no cache: the same separable order (axis 0, then 1, then 2).
fn direct(f: &Field<'_>, p: [f64; 3]) -> [f64; 3] {
    let mut ci = f.maps.cindex(p);
    if !inside_valid_region(&mut ci, f.maps.size) {
        return p;
    }
    let (mut w1, mut start) = ([[0f64; 4]; 3], [0usize; 3]);
    for j in 0..3 {
        let s = itk_floor(ci[j] + 0.5 - 1.5);
        start[j] = s as usize;
        let mut x = ci[j] - s as f64;
        for w in w1[j].iter_mut() {
            *w = kernel3(x);
            x -= 1.0;
        }
    }
    let [_, ny, nz] = f.maps.size;
    let mut out = [0f64; 3];
    for (c, &wc) in w1[2].iter().enumerate() {
        let z = start[2] + c;
        let mut pc = [0f64; 3];
        for (b, &wb) in w1[1].iter().enumerate() {
            let mut pb = [0f64; 3];
            for (a, &wa) in w1[0].iter().enumerate() {
                let at = (((start[0] + a) * ny + start[1] + b) * nz + z) * 3;
                for (v, &k) in pb.iter_mut().zip(&f.coef[at..at + 3]) {
                    *v += wa * k;
                }
            }
            for (q, v) in pc.iter_mut().zip(pb) {
                *q += wb * v;
            }
        }
        for (o, v) in out.iter_mut().zip(pc) {
            *o += wc * v;
        }
    }
    [out[0] + p[0], out[1] + p[1], out[2] + p[2]]
}

fn image(size: [usize; 3], rot: f64) -> Grid {
    let (c, s) = (rot.cos(), rot.sin());
    Grid {
        size,
        origin: [3.0, -2.0, 1.5],
        spacing: [0.9, 1.1, 2.0],
        direction: [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

#[test]
fn cached_map_is_the_direct_sum_bitwise() {
    // 2-D (one voxel along axis 2: only the axis-0 cache hits), 3-D (both hit) and an oblique
    // 2-D grid (neither hits); visited row by row, then out of order so every key changes.
    for (size, rot) in [([40, 33, 1], 0.0), ([12, 10, 9], 0.0), ([30, 27, 1], 0.3)] {
        let g = image(size, rot);
        let c = control_grid(&g, [5, 4, 1]).unwrap();
        let n = c.size.iter().product::<usize>() * 3;
        let mut coef: Vec<f64> = (0..n)
            .map(|i| ((i * 7919) % 97) as f64 * 0.11 - 5.0)
            .collect();
        coef[n / 3] = f64::NAN;
        coef[n / 2] = f64::INFINITY;
        let f = Field::new(&c, &coef).unwrap();
        let maps = g.maps().unwrap();
        let mut pts: Vec<[f64; 3]> = Vec::new();
        for i in 0..size[0] {
            for j in 0..size[1] {
                for k in 0..size[2] {
                    pts.push(maps.point([i as f64, j as f64, k as f64]));
                }
            }
        }
        let shuffled: Vec<[f64; 3]> = (0..pts.len()).map(|i| pts[(i * 31) % pts.len()]).collect();
        for p in pts.iter().chain(&shuffled) {
            let (a, b) = (f.map(*p), direct(&f, *p));
            assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits), "{size:?} {p:?}");
        }
    }
}
