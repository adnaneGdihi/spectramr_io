//! The lane transform against the DFT's definition and its own inverse.

use super::*;

type C64 = Complex<f64>;

fn draw(plan: &Lanes) -> Vec<Line> {
    let mut v = vec![Line::default(); plan.lines()];
    crate::rng::Stream::from_owner_seed(5)
        .fill_normal_f32(0, floats(&mut v))
        .unwrap();
    v
}

fn line(x: &[Line], k: usize) -> Vec<C64> {
    let (l, mut x) = (lanes(), x.to_vec());
    let of = |v: &[f32]| Complex::new(v[k].into(), v[l + k].into());
    floats(&mut x).chunks(2 * l).map(of).collect()
}

fn off(a: &[C64], b: &[C64]) -> f64 {
    let gap: f64 = a.iter().zip(b).map(|(a, b)| (a - b).norm_sqr()).sum();
    (gap / b.iter().map(C64::norm_sqr).sum::<f64>()).sqrt()
}

#[test]
fn each_lane_is_the_dft_in_the_stated_order_and_back_undoes_it() {
    let own = [
        1, 2, 3, 4, 5, 6, 8, 9, 12, 15, 16, 20, 60, 64, 128, 225, 256, 320, 384,
    ];
    for (n, own) in own
        .map(|n| (n, true))
        .into_iter()
        .chain([7, 46, 368].map(|n| (n, false)))
    {
        let plan = Lanes::new(n);
        assert_eq!(plan.other.is_none(), own, "{n}");
        let mut seen = plan.order().to_vec();
        seen.sort_unstable();
        assert!(seen.into_iter().eq(0..n), "{n}: an order");
        let x = draw(&plan);
        let mut y = x.clone();
        plan.forward(&mut y);
        for l in [0, lanes() - 1] {
            let from = line(&x, l);
            let turn = |j: usize, k: usize| -std::f64::consts::TAU * (j * k % n) as f64 / n as f64;
            let at = |k: &usize| {
                (from.iter().enumerate())
                    .map(|(j, z)| z * C64::cis(turn(j, *k)))
                    .sum()
            };
            let want: Vec<C64> = plan.order().iter().map(at).collect();
            let e = off(&line(&y, l), &want);
            assert!(e < 2e-7, "{n}: {e}");
        }
        plan.back(&mut y);
        let back: Vec<_> = line(&y, 1).iter().map(|z| z / n as f64).collect();
        assert!(off(&back, &line(&x, 1)) < 3e-7, "{n}");
    }
}

#[test]
fn a_lane_does_not_see_its_neighbours() {
    let (plan, l) = (Lanes::new(60), lanes());
    let mut all = draw(&plan);
    let mut alone = all.clone();
    for v in floats(&mut alone).chunks_mut(l) {
        v.iter_mut()
            .enumerate()
            .for_each(|(k, v)| *v *= f32::from(k == 2));
    }
    for v in [&mut alone, &mut all] {
        plan.forward(v);
        plan.back(v);
    }
    assert!(line(&alone, 2) == line(&all, 2));
}
