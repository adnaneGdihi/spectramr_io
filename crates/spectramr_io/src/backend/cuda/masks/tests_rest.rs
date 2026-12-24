//! The Poisson-disc, k-t, SLE and 2-D repetition-pair kernels against the host's, bitwise per
//! (seed, index). Each GPU test skips when the machine has no GPU (`tests::gpu`); the source gate
//! needs none.

use super::rep2d::{self, Pair};
use super::tests::{buf, gpu, up};
use super::{kt, poisson, sle};
use crate::backend::cuda::runtime::rt::Launch;
use crate::masks::kt::{KT_ACS, KtMask};
use crate::masks::poisson::{MaskProblem, bisect_radius, draw_batch_into};
use crate::masks::rep::Mode;
use crate::masks::rep_draw::{Draw, Pattern};
use crate::masks::rules::{acs_lines, acs_window};
use crate::masks::sle as host_sle;
use crate::rng::{DrawId, Item, Stream};

fn grids(h: usize, w: usize, edge: usize, centre: usize) -> (Vec<u8>, Vec<u8>) {
    let sup: Vec<u8> = (0..h * w)
        .map(|i| u8::from(i % w >= edge && i % w < w - edge))
        .collect();
    let calib = (0..h * w)
        .map(|i| {
            let (y, x) = (i / w, i % w);
            let (c0, c1) = (h / 2 - centre / 2, h / 2 + centre / 2);
            let (d0, d1) = (w / 2 - centre / 2, w / 2 + centre / 2);
            u8::from(y >= c0 && y < c1 && x >= d0 && x < d1 && sup[i] != 0)
        })
        .collect();
    (sup, calib)
}

fn bools(v: &[u8]) -> Vec<bool> {
    v.iter().map(|&x| x != 0).collect()
}

#[test]
fn device_poisson_masks_are_the_hosts_per_seed_and_index() {
    let Some(l) = gpu() else { return };
    // (h, w, edge, centre, count, radius): a trim, a top-up (radius too large to saturate) and a
    // radius of zero, which blocks nothing but the bin itself.
    let cases = [
        (48, 40, 4, 8, 400, 2.0),
        (48, 40, 4, 8, 900, 6.0),
        (33, 27, 2, 5, 300, 0.0),
        (64, 64, 0, 10, 700, 1.5),
    ];
    let lr = rep2d::launch(0, 0).unwrap();
    for (h, w, edge, centre, count, radius) in cases {
        let (sup, calib) = grids(h, w, edge, centre);
        let p = MaskProblem::new(&bools(&sup), &bools(&calib), (h, w), count, radius, 3.0).unwrap();
        for (seed, first) in [
            (7u64, 0u64),
            (u64::MAX, 5),
            (0xDEAD_BEEF_1234_5678, 1 << 33),
        ] {
            let batch = 5;
            let mut want = vec![false; batch * h * w];
            let mut tops = vec![0u32; batch];
            draw_batch_into(&p, seed, first, &mut want, &mut tops).unwrap();
            let (out, st, tp) = (buf(batch * h * w), buf(4 * batch), buf(4 * batch));
            let scratch = buf(4 * batch * poisson::scratch_words(h * w));
            poisson::masks(
                &lr,
                (up(&l, &sup), up(&l, &calib)),
                (h, w),
                (count, radius, 3.0),
                (seed, first),
                (out, scratch, st, tp),
                batch,
            )
            .unwrap();
            let got: Vec<u8> = l.read(out, batch * h * w).unwrap();
            assert!(
                bools(&got) == want,
                "{h}x{w} count {count} r {radius} seed {seed}"
            );
            assert_eq!(l.read::<u32>(tp, batch).unwrap(), tops);
            assert_eq!(l.read::<i32>(st, batch).unwrap(), vec![0; batch]);
        }
    }
}

#[test]
fn device_poisson_refuses_by_status_what_the_host_refuses() {
    let Some(l) = gpu() else { return };
    let lr = rep2d::launch(0, 0).unwrap();
    let (h, w) = (16, 16);
    let (sup, calib) = grids(h, w, 2, 4);
    let run = |sup: &[u8], calib: &[u8], count: usize| {
        let (out, st, tp) = (buf(h * w), buf(4), buf(4));
        let scratch = buf(4 * poisson::scratch_words(h * w));
        let (s, c) = (up(&l, sup), up(&l, calib));
        poisson::masks(
            &lr,
            (s, c),
            (h, w),
            (count, 1.0, 3.0),
            (1, 0),
            (out, scratch, st, tp),
            1,
        )
        .unwrap();
        l.read::<i32>(st, 1).unwrap()[0]
    };
    let mut outside = calib.clone();
    outside[0] = 1;
    assert_eq!(run(&sup, &outside, 100), 1);
    assert_eq!(run(&sup, &calib, 4), 2);
    assert_eq!(run(&sup, &calib, 10_000), 3);
}

#[test]
fn device_radius_is_the_hosts_bisection() {
    let Some(l) = gpu() else { return };
    let lr = rep2d::launch(0, 0).unwrap();
    for (h, w, need) in [(48usize, 40usize, 300usize), (32, 32, 90), (31, 45, 400)] {
        let (sup, calib) = grids(h, w, 3, 6);
        let allowed: Vec<bool> = sup
            .iter()
            .zip(&calib)
            .map(|(&s, &c)| s != 0 && c == 0)
            .collect();
        let want = bisect_radius(&allowed, h, w, need, 3.0);
        let (out, kept) = (buf(8), buf(h * w));
        let scratch = buf(4 * poisson::scratch_words(h * w));
        poisson::radius(
            &lr,
            (up(&l, &sup), up(&l, &calib)),
            (h, w),
            (need, 3.0),
            (scratch, kept, out),
        )
        .unwrap();
        let got: Vec<f64> = l.read(out, 1).unwrap();
        assert_eq!(got[0].to_bits(), want.to_bits(), "{h}x{w} need {need}");
    }
}

#[test]
fn device_kt_masks_are_the_hosts_per_frame() {
    let Some(l) = gpu() else { return };
    let lr = rep2d::launch(0, 0).unwrap();
    for (grid, r, cf, sigma, frames) in [
        ([12usize, 9usize], 4.0, 0.25, 0.4, 3usize),
        ([32, 32], 6.0, 0.1, 0.35, 4),
        ([33, 17], 2.5, 0.0, 1.0, 2),
    ] {
        let m = KtMask {
            grid,
            acceleration: r,
            center_fraction: cf,
            sigma,
        };
        let n = grid[0] * grid[1];
        let (seed, start) = (0xC0FFEE_u64, (n * 7) as u64);
        let mut u = vec![0f32; frames * n];
        Stream::from_owner_seed(seed)
            .fill_uniform_f32(start, &mut u)
            .unwrap();
        let want = m.mask(frames, &u).unwrap();
        let (budget, _) = m.plan().unwrap();
        let (rows, cols) = (
            acs_lines(grid[0], cf, KT_ACS),
            acs_lines(grid[1], cf, KT_ACS),
        );
        let k = kt::Kt {
            rows: (rows.start, rows.end),
            cols: (cols.start, cols.end),
            two_s2: (2.0 * sigma.powf(2.0)) as f32,
            clamp: (1e-12f64 as f32, (1.0 - 1e-7f64) as f32),
            line: false,
        };
        let out = buf(4 * frames * n);
        kt::mask(
            &lr,
            (seed, start),
            (grid[0], grid[1]),
            budget,
            &k,
            frames,
            out,
        )
        .unwrap();
        let got: Vec<f32> = l.read(out, frames * n).unwrap();
        assert_eq!(got, want, "grid {grid:?} R {r}");
    }
}

#[test]
fn device_sle_budget_is_the_hosts_with_its_shots() {
    let Some(l) = gpu() else { return };
    let lr = rep2d::launch(0, 0).unwrap();
    for (h, w, points, banded) in [
        (16usize, 16usize, 60usize, false),
        (24, 20, 150, true),
        (9, 31, 70, true),
    ] {
        let allowed: Vec<u8> = (0..h * w)
            .map(|i| u8::from(!banded || (i / w) % 5 != 0))
            .collect();
        let free = allowed.iter().filter(|&&a| a != 0).count();
        let points = points.min(free);
        let seeds = [11u64, u64::MAX - 3];
        let batch = seeds.len();
        let steps = 2 * h.max(w);
        let mut all = Vec::new();
        for _ in 0..batch {
            all.extend_from_slice(&allowed);
        }
        let (out, shots, st) = (buf(batch * h * w), buf(4 * batch), buf(4 * batch));
        let scratch = buf(batch * sle::scratch_bytes(steps));
        let g = sle::Sle {
            grid: (h, w),
            steps,
            max_traces: host_sle::MAX_TRACES,
            kappa: host_sle::KAPPA,
        };
        let n = [points as i64; 2];
        sle::budget(
            &lr,
            (up(&l, &seeds), up(&l, &n), up(&l, &all)),
            &g,
            (out, scratch, shots, st),
            batch,
        )
        .unwrap();
        let got: Vec<u8> = l.read(out, batch * h * w).unwrap();
        let shot: Vec<i32> = l.read(shots, batch).unwrap();
        for (b, &seed) in seeds.iter().enumerate() {
            let (want, used) =
                host_sle::sle_budget(h, w, points, Some(&allowed), &Stream::from_owner_seed(seed))
                    .unwrap();
            assert_eq!(
                got[b * h * w..(b + 1) * h * w],
                want[..],
                "{h}x{w} seed {seed}"
            );
            assert_eq!(shot[b] as usize, used);
        }
        assert_eq!(l.read::<i32>(st, batch).unwrap(), vec![0; batch]);
    }
}

#[test]
fn device_sle_reports_a_budget_over_the_allowed_bins() {
    let Some(l) = gpu() else { return };
    let lr = rep2d::launch(0, 0).unwrap();
    let (h, w) = (8, 8);
    let allowed = vec![0u8; h * w];
    let g = sle::Sle {
        grid: (h, w),
        steps: 16,
        max_traces: 4096,
        kappa: 2.0,
    };
    let (out, shots, st) = (buf(h * w), buf(4), buf(4));
    let scratch = buf(sle::scratch_bytes(16));
    sle::budget(
        &lr,
        (up(&l, &[1u64]), up(&l, &[3i64]), up(&l, &allowed)),
        &g,
        (out, scratch, shots, st),
        1,
    )
    .unwrap();
    assert_eq!(l.read::<i32>(st, 1).unwrap(), [1]);
}

/// The device pair of every slot of `supports` for `pattern`, against `Draw::grid`: a slot the
/// host refuses must carry a non-zero status, any other is bitwise (masks, achieved R).
fn check_pairs(
    l: &Launch,
    pattern: (rep2d::Pattern, Pattern, &str),
    dims: (usize, usize),
    mode: Mode,
    r: f64,
) -> usize {
    let (dev_pattern, host_pattern, name) = pattern;
    let (h, w) = dims;
    let slices = 3usize;
    let lr = rep2d::launch(0, 0).unwrap();
    let code = match mode {
        Mode::Independent => 0,
        Mode::Same => 1,
        Mode::FullTarget => 2,
        Mode::Complementary => 3,
    };
    let supports: Vec<Vec<u8>> = (0..slices)
        .map(|s| (0..w).map(|x| u8::from(x >= 2 + s && x < w - 2)).collect())
        .collect();
    let flags: Vec<u32> = supports.iter().flatten().map(|&v| u32::from(v)).collect();
    let (seed, cf) = (3i64, 0.12);
    let mut keys = Vec::new();
    for s in 0..slices as i64 {
        for tag in ["m1", "m2"] {
            let id = DrawId::RepMask {
                file_id: "scan",
                slice: s,
                tag,
            };
            keys.push(id.stream(Item::Int(i128::from(seed))).unwrap().seed());
        }
    }
    let slots = slices;
    let (m1, m2, ach, st) = (
        buf(slots * h * w),
        buf(slots * h * w),
        buf(8 * slots),
        buf(4 * slots),
    );
    let scratch = buf(4 * slots * rep2d::scratch_words_for(dev_pattern, h * w));
    let (rows, cols) = acs_window(h, w, cf);
    let pair = Pair {
        pattern: dev_pattern,
        dims: (1, slots, h),
        acceleration: r,
        mode: code,
        window: [rows.start, rows.end, cols.start, cols.end],
    };
    rep2d::draw(
        &lr,
        (up(l, &flags), up(l, &keys)),
        (m1, m2, ach, st, scratch),
        &pair,
        w,
    )
    .unwrap();
    let (g1, g2): (Vec<u8>, Vec<u8>) = (
        l.read(m1, slots * h * w).unwrap(),
        l.read(m2, slots * h * w).unwrap(),
    );
    let (ga, gs): (Vec<f64>, Vec<i32>) = (l.read(ach, slots).unwrap(), l.read(st, slots).unwrap());
    let d = Draw {
        pattern: host_pattern,
        name,
        acceleration: r,
        center_fraction: cf,
        mode,
        seed,
        file_id: "scan",
        given: None,
    };
    let mut agreed = 0;
    for s in 0..slices {
        let who = format!("{name} {mode:?} R {r} slice {s}");
        match d.grid(&supports[s], h, s as i64) {
            Ok((a, b, achieved)) => {
                let k = s * h * w..(s + 1) * h * w;
                assert_eq!(gs[s], 0, "{who}");
                assert_eq!(g1[k.clone()], a[..], "M1 {who}");
                assert_eq!(g2[k], b[..], "M2 {who}");
                assert_eq!(ga[s].to_bits(), achieved.to_bits(), "{who}");
                agreed += 1;
            }
            Err(_) => assert_ne!(gs[s], 0, "the host refuses {who}"),
        }
    }
    agreed
}

const PATTERNS: [(rep2d::Pattern, Pattern, &str); 4] = [
    (rep2d::Pattern::Poisson, Pattern::Poisson, "poisson_disk"),
    (rep2d::Pattern::Radial, Pattern::Radial, "radial"),
    (rep2d::Pattern::Radial, Pattern::Radial, "golden_angle"),
    (rep2d::Pattern::Spiral, Pattern::Spiral, "spiral"),
];

#[test]
fn device_rep_pairs_are_the_hosts_in_every_mode() {
    let Some(l) = gpu() else { return };
    for pattern in PATTERNS {
        let mut agreed = 0;
        for (mode, r) in [
            (Mode::Independent, 4.0),
            (Mode::Same, 4.0),
            (Mode::FullTarget, 3.0),
            (Mode::Complementary, 4.0),
            (Mode::Complementary, 1.8),
        ] {
            agreed += check_pairs(&l, pattern, (48, 40), mode, r);
        }
        assert!(
            agreed > 0,
            "{}: the host drew no pair to compare",
            pattern.2
        );
    }
}

#[test]
fn device_trajectory_pairs_refuse_what_the_host_refuses() {
    let Some(l) = gpu() else { return };
    // R below 1 asks for more bins than the grid has, and a tiny grid cannot hold the window.
    for pattern in &PATTERNS[1..] {
        check_pairs(&l, *pattern, (16, 12), Mode::Same, 0.8);
        check_pairs(&l, *pattern, (16, 12), Mode::Independent, 12.0);
    }
}

/// The libm functions a device source may not call: they are not the host's value.
const NATIVE: [&str; 9] = [
    "expf", "logf", "sinf", "cosf", "hypotf", "hypot", "log", "sin", "cos",
];

fn native_calls(src: &str) -> Vec<String> {
    let mut hits = Vec::new();
    for line in src.lines() {
        let code = line.split("//").next().unwrap_or("");
        for name in NATIVE {
            let bytes = code.as_bytes();
            for (i, _) in code.match_indices(name) {
                let before = i.checked_sub(1).map(|j| bytes[j]);
                let ident =
                    |c: Option<u8>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_');
                let after = code[i + name.len()..].trim_start();
                if !ident(before) && after.starts_with('(') {
                    hits.push(name.to_string());
                }
            }
        }
    }
    hits
}

#[test]
fn the_masks_sources_call_no_native_libm() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/cuda/masks");
    for f in ["poisson.cu", "kt.cu", "sle.cu", "rep2d.cu", "rep_traj.cu"] {
        let src = std::fs::read_to_string(dir.join(f)).unwrap();
        assert!(
            native_calls(&src).is_empty(),
            "{f}: {:?}",
            native_calls(&src)
        );
    }
}

#[test]
fn a_native_log_or_sine_in_a_masks_source_goes_red() {
    for planted in [
        "float k = logf(u);",
        "double s = sin (x);",
        "float h = hypotf(a, b);\n",
        "return cosf(t);",
    ] {
        assert!(!native_calls(planted).is_empty(), "{planted}");
    }
    // A name inside a longer identifier or a comment is not a call.
    assert!(native_calls("float k = cephes_ln(u); // logf(u)").is_empty());
    assert!(native_calls("double a = fd_log(x), b = rt_sincos_d(x);").is_empty());
}
