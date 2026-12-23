//! The fused normal operator against the operations it stands for.

use super::super::space::{C32, Coils, Grid, Lead, Space, apart};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::{draw, off};

const FRAMES: usize = 2;

/// Weights of three items: alike along the rows, along the columns, and neither.
fn weights((h, w): (usize, usize)) -> Vec<f32> {
    let v =
        |seed: u64, n: usize| -> Vec<f32> { draw(seed, n).iter().map(|z| z.re.abs()).collect() };
    let mut out = vec![];
    for f in 0..FRAMES as u64 {
        let line = v(f, w);
        out.extend((0..h * w).map(|e| line[e % w]));
    }
    for f in 0..FRAMES as u64 {
        let line = v(9 + f, h);
        out.extend((0..h * w).map(|e| line[e / w]));
    }
    out.extend(v(20, FRAMES * h * w));
    out
}

#[test]
fn the_fused_operator_is_the_sequence_and_keeps_its_bits_in_any_batch_and_on_any_threads() {
    for (h, w) in [(12, 20), (9, 7), (32, 24), (1, 16), (36, 45), (46, 32)] {
        for (coils, sets) in [(1, 1), (5, 1), (3, 2)] {
            let (hw, own) = (
                h * w,
                Lead {
                    items: 3,
                    frames: FRAMES,
                },
            );
            let c = Coils {
                grid: Grid {
                    items: 3,
                    frames: FRAMES,
                    h,
                    w,
                },
                coils,
                sets,
                maps: own,
            };
            let with_maps = coils > 1;
            let (image, data) = (c.image(), c.data());
            let x = draw(3, 3 * image);
            let maps = draw(4, 3 * FRAMES * sets * coils * hw);
            let centred = weights((h, w));
            let run = |fused: bool, threads: usize, at: Option<usize>| -> Vec<C32> {
                let items = if at.is_some() { 1 } else { 3 };
                let cut = |n: usize| at.map_or(0..3 * n, |i| i * n..(i + 1) * n);
                let lead = Lead {
                    items,
                    frames: FRAMES,
                };
                let c = Coils {
                    grid: Grid { items, ..c.grid },
                    maps: lead,
                    ..c
                };
                let s = CpuSpace::new(items, threads);
                let raw = CpuWeights::In(&centred[cut(FRAMES * hw)]);
                let p = s.dft_order((&raw, lead), (h, w), true).unwrap();
                let m = CpuVector::In(&maps[cut(maps.len() / 3)]);
                let m = with_maps.then_some(&m);
                let x = CpuVector::In(&x[cut(image)]);
                let (mut y, mut out) = (s.vector(data).unwrap(), s.vector(image).unwrap());
                if fused {
                    s.gram(&c, m, (&p, lead), &x, (&mut y, &mut out)).unwrap();
                } else {
                    apart(&s, &c, m, (&p, lead), &x, (&mut y, &mut out)).unwrap();
                }
                out.get().to_vec()
            };
            let (all, want) = (run(true, 1, None), run(false, 1, None));
            let what = format!("{h}x{w}, {coils} coils, {sets} sets");
            for i in 0..3 {
                let r = i * image..(i + 1) * image;
                assert!(
                    off(&all[r.clone()], &want[r.clone()]) < 5e-7,
                    "{what}, item {i}"
                );
                assert!(
                    all[r] == run(true, 1, Some(i))[..],
                    "{what}: item {i} alone"
                );
            }
            assert!(all == run(true, 3, None), "{what}: threads");
        }
    }
}
