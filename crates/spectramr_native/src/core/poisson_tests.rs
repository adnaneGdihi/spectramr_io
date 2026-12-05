use super::sampler::half_width;
use super::*;

const H: usize = 40;
const W: usize = 36;
const SLOPE: f64 = 3.0;

/// Support: every column but the outer three on each side; centre: an 8 x 8 square.
fn grids() -> (Vec<bool>, Vec<bool>) {
    let mut support = vec![false; H * W];
    let mut calib = vec![false; H * W];
    for y in 0..H {
        for x in 0..W {
            support[y * W + x] = (3..W - 3).contains(&x);
            calib[y * W + x] =
                (H / 2 - 4..H / 2 + 4).contains(&y) && (W / 2 - 4..W / 2 + 4).contains(&x);
        }
    }
    (support, calib)
}

/// Order-free distance rule: no two kept bins with `16 d^2 < min(q_i, q_j)^2`.
fn distance_rule_holds(kept: &[bool], q: &[i32]) -> bool {
    let pts: Vec<usize> = (0..H * W).filter(|&i| kept[i]).collect();
    pts.iter().enumerate().all(|(a, &i)| {
        pts[a + 1..].iter().all(|&j| {
            let (dy, dx) = (
                (i / W) as i64 - (j / W) as i64,
                (i % W) as i64 - (j % W) as i64,
            );
            let m = i64::from(q[i].min(q[j]));
            16 * (dy * dy + dx * dx) >= m * m
        })
    })
}

fn problem(count: usize, radius: f64) -> MaskProblem {
    let (support, calib) = grids();
    MaskProblem::new(&support, &calib, (H, W), count, radius, SLOPE).unwrap()
}

#[test]
fn saturated_sets_obey_the_distance_rule_and_stay_in_allowed() {
    let (support, _) = grids();
    let g = Geometry::new(&support, H, W, 1.3, SLOPE);
    let q = quantised_radius(H, W, 1.3, SLOPE);
    let mut out = vec![false; 6 * H * W];
    saturate_batch_into(&g, 11, 0, &mut out).unwrap();
    for kept in out.chunks(H * W) {
        assert!(kept.iter().zip(&support).all(|(&k, &s)| !k || s));
        assert!(distance_rule_holds(kept, &q));
        assert!(kept.iter().any(|&k| k));
    }
}

#[test]
fn masks_hold_the_exact_count_and_the_whole_centre() {
    let (support, calib) = grids();
    let count = support.iter().filter(|&&s| s).count() / 4;
    let radius = bisect_radius(
        &support
            .iter()
            .zip(&calib)
            .map(|(&s, &c)| s && !c)
            .collect::<Vec<_>>(),
        H,
        W,
        count - 64,
        SLOPE,
    );
    let p = problem(count, radius);
    let q = quantised_radius(H, W, radius, SLOPE);
    let mut out = vec![false; 16 * H * W];
    let mut topups = vec![0u32; 16];
    draw_batch_into(&p, 5, 0, &mut out, &mut topups).unwrap();
    for (mask, &t) in out.chunks(H * W).zip(&topups) {
        assert_eq!(mask.iter().filter(|&&m| m).count(), count);
        assert!(calib.iter().zip(mask).all(|(&c, &m)| !c || m));
        assert!(mask.iter().zip(&support).all(|(&m, &s)| !m || s));
        if t == 0 {
            let poisson: Vec<bool> = mask.iter().zip(&calib).map(|(&m, &c)| m && !c).collect();
            assert!(distance_rule_holds(&poisson, &q));
        }
    }
}

#[test]
fn output_does_not_depend_on_the_thread_count() {
    // The batch runs on every core's scoped thread; one sample per call runs inline.
    let p = problem(300, 1.1);
    let mut batched = (vec![false; 24 * H * W], vec![0u32; 24]);
    draw_batch_into(&p, 99, 7, &mut batched.0, &mut batched.1).unwrap();
    let mut inline = (vec![false; 24 * H * W], vec![0u32; 24]);
    for (b, (mask, t)) in inline
        .0
        .chunks_mut(H * W)
        .zip(inline.1.chunks_mut(1))
        .enumerate()
    {
        draw_batch_into(&p, 99, 7 + b as u64, mask, t).unwrap();
    }
    assert_eq!(batched, inline);
}

#[test]
fn a_split_batch_equals_the_whole_batch() {
    let p = problem(300, 1.1);
    let mut whole = vec![false; 8 * H * W];
    let mut t = vec![0u32; 8];
    draw_batch_into(&p, 3, 0, &mut whole, &mut t).unwrap();
    let mut parts = vec![false; 8 * H * W];
    let (a, b) = parts.split_at_mut(4 * H * W);
    let (ta, tb) = t.split_at_mut(4);
    draw_batch_into(&p, 3, 0, a, ta).unwrap();
    draw_batch_into(&p, 3, 4, b, tb).unwrap();
    assert_eq!(whole, parts);
}

#[test]
fn seeds_and_samples_change_the_mask() {
    let p = problem(300, 1.1);
    let draw = |seed| {
        let mut out = vec![false; 2 * H * W];
        draw_batch_into(&p, seed, 0, &mut out, &mut [0u32; 2]).unwrap();
        out
    };
    let (a, b) = (draw(1), draw(2));
    assert_ne!(a, b);
    assert_ne!(a[..H * W], a[H * W..]);
    assert_eq!(a, draw(1));
}

#[test]
fn invalid_problems_are_rejected() {
    let (support, calib) = grids();
    let n_calib = calib.iter().filter(|&&c| c).count();
    let n_support = support.iter().filter(|&&s| s).count();
    let mk =
        |s: &[bool], c: &[bool], count, r| MaskProblem::new(s, c, (H, W), count, r, SLOPE).err();
    assert!(mk(&support, &calib, n_calib, 1.0).is_some());
    assert!(mk(&support, &calib, n_support + 1, 1.0).is_some());
    assert!(mk(&support, &calib, 300, f64::NAN).is_some());
    assert!(mk(&support, &calib, 300, -1.0).is_some());
    let mut outside = calib.clone();
    outside[0] = true; // column 0 is not supported
    assert!(mk(&support, &outside, 300, 1.0).is_some());
    assert!(check_params(1.0, f64::INFINITY).is_err());
}

#[test]
fn a_zero_radius_keeps_every_allowed_bin() {
    let (support, _) = grids();
    let g = Geometry::new(&support, H, W, 0.0, SLOPE);
    let mut out = vec![false; H * W];
    saturate_batch_into(&g, 0, 0, &mut out).unwrap();
    assert_eq!(out, support);
}

/// The table the linear search built before the closed form, kept as the oracle.
fn searched_half_width(q: i64, dy: i64, cap: i64) -> i64 {
    let mut hw = -1i64;
    while hw < cap && 16 * (dy * dy + (hw + 1) * (hw + 1)) < q * q {
        hw += 1;
    }
    hw
}

#[test]
fn closed_form_half_width_equals_the_linear_search() {
    for q in 0..=260 {
        for dy in 0..=70 {
            assert_eq!(
                half_width(q, dy),
                searched_half_width(q, dy, i64::MAX),
                "q={q} dy={dy}"
            );
        }
    }
    // The largest admitted `q` (`check_params` caps it at 1e9) must not overflow.
    let q = 1_000_000_000i64;
    let hw = half_width(q, 3);
    assert!(16 * (9 + hw * hw) < q * q && 16 * (9 + (hw + 1) * (hw + 1)) >= q * q);
}

#[test]
fn a_radius_far_beyond_an_anisotropic_grid_keeps_one_bin_quickly() {
    // 32 x 1024 at radius 512 took 4.8 s when every disc row was searched up to max(h, w).
    let (h, w) = (32, 1024);
    let allowed = vec![true; h * w];
    let started = std::time::Instant::now();
    let g = Geometry::new(&allowed, h, w, 512.0, 3.0);
    let mut out = vec![false; h * w];
    saturate_batch_into(&g, 1, 0, &mut out).unwrap();
    assert_eq!(out.iter().filter(|&&k| k).count(), 1);
    assert!(
        started.elapsed().as_millis() < 3000, // loose for debug builds
        "{:?}",
        started.elapsed()
    );
}
