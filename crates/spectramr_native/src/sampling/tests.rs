use super::super::rng::Stream;
use super::aggregate::{accumulate, crop_box, paste};
use super::grid::locations;
use super::weighted::{
    admissible, clear_borders, cumulative, label_probability, normalised_cumulative,
};

#[test]
fn admissible_centres_are_the_owners_cleared_borders() {
    // even patch: centre p/2; odd: (p-1)/2 on both sides
    assert_eq!(
        admissible([8, 8, 8], [3, 4, 1]).unwrap(),
        [(1, 7), (2, 7), (0, 8)]
    );
    assert!(admissible([4, 4, 4], [5, 1, 1]).is_err());
    let mut m = vec![1u8; 4 * 5 * 6];
    clear_borders(&mut m, [4, 5, 6], [3, 3, 4]).unwrap();
    let kept: Vec<usize> = (0..m.len()).filter(|&k| m[k] == 1).collect();
    let want: Vec<usize> = (0..120)
        .filter(|&k| {
            let (x, y, z) = (k / 30, k / 6 % 5, k % 6);
            (1..3).contains(&x) && (1..4).contains(&y) && (2..5).contains(&z)
        })
        .collect();
    assert_eq!(kept, want);
}

#[test]
fn cumulative_weights_skip_the_borders_and_draws_never_pick_a_zero() {
    let shape = [5, 5, 5];
    let map: Vec<f32> = (0..125).map(|k| (k % 7) as f32).collect();
    let mut cdf = vec![0.0; 125];
    let total = cumulative(&map, shape, [3, 3, 3], &mut cdf).unwrap();
    let b = admissible(shape, [3, 3, 3]).unwrap();
    for i in 0..400 {
        let k = Stream::from_seed(9).sample_cdf(i, &cdf).unwrap();
        let (x, y, z) = (k / 25, k / 5 % 5, k % 5);
        assert!(map[k] > 0.0 && (b[0].0..b[0].1).contains(&x) && (b[1].0..b[1].1).contains(&y));
        assert!((b[2].0..b[2].1).contains(&z));
    }
    assert!(total > 0.0 && cdf[124] == total);
}

#[test]
fn normalised_cumulative_ends_at_one_and_checks_lengths() {
    let mut out = [0.0; 4];
    normalised_cumulative(&[1.0, 0.0, 2.0, 1.0], &mut out).unwrap();
    assert_eq!(out, [0.25, 0.25, 0.75, 1.0]);
    assert!(normalised_cumulative(&[1.0], &mut out).is_err());
}

#[test]
fn single_channel_label_probability_splits_each_label_evenly() {
    let shape = [4, 4, 4];
    let lab: Vec<f32> = (0..64).map(|k| (k % 3) as f32).collect();
    let p = label_probability(&lab, 1, shape, &[(1, 0.75), (2, 0.25)], [1, 1, 1]).unwrap();
    let ones = lab.iter().filter(|&&v| v == 1.0).count() as f32;
    assert!(lab.iter().zip(&p).all(|(&l, &q)| match l as i32 {
        1 => q == 0.75 / ones,
        2 => q > 0.0,
        _ => q == 0.0,
    }));
}

#[test]
fn grid_locations_follow_the_stride_and_the_flush_border() {
    let l = locations([8, 8, 5], [4, 4, 4], [2, 2, 2]).unwrap();
    assert_eq!(l.len(), 3 * 3 * 2);
    assert_eq!(l[0], [0, 0, 0, 4, 4, 4]);
    assert_eq!(l[1], [0, 0, 1, 4, 4, 5]);
    assert!(l.windows(2).all(|w| w[0] < w[1]));
    assert!(
        locations([8, 8, 8], [3, 3, 3], [1, 1, 1])
            .unwrap_err()
            .to_string()
            .contains("even")
    );
}

#[test]
fn crop_mode_pastes_the_inner_part_and_accumulate_adds_in_order() {
    assert_eq!(
        crop_box([0, 2, 4, 4, 6, 8], [2, 2, 2], [8, 8, 8], false, [4, 4, 4]).unwrap(),
        ([0, 1, 1], [3, 3, 4], [0, 3, 5])
    );
    let patch: Vec<f32> = (0..8).map(|v| v as f32).collect();
    let mut out = vec![0.0f32; 27];
    paste(
        &mut out,
        [1, 3, 3, 3],
        &patch,
        [1, 2, 2, 2],
        ([0; 3], [2; 3], [1, 1, 1]),
    )
    .unwrap();
    assert_eq!(out[13], 0.0);
    assert_eq!(out[26], 7.0);
    let mut mask = vec![0.0f32; 27];
    let w = vec![0.5f32; 8];
    for _ in 0..2 {
        accumulate(
            &mut out,
            &mut mask,
            [1, 3, 3, 3],
            &patch,
            [1, 2, 2, 2],
            [0; 3],
            Some(&w),
        )
        .unwrap();
    }
    assert_eq!(out[1], 0.5 + 0.5);
    assert_eq!(mask[0], 1.0);
    assert!(
        paste(
            &mut out,
            [1, 3, 3, 3],
            &patch,
            [1, 2, 2, 2],
            ([0; 3], [2; 3], [2, 2, 2])
        )
        .is_err()
    );
}
