//! The normal equations of the basis fits against finite differences of the residual norm.

use super::model::Rows;
use super::normal::{Normal, penalties};
use super::table;
use super::{Lcm, LcmTable, Window};
use crate::solvers::space::C32;
use num_complex::Complex64 as C64;
use std::f64::consts::TAU;

const N: usize = 64;

fn job(window: Option<Window>) -> Lcm {
    Lcm {
        n: N,
        skip: if window.is_some() { 0 } else { 3 },
        k: 2,
        window,
        h_w: 1,
        dt: 1e-3,
        reach: 10.0,
        widest: 20.0,
        sd: [0.7, 1.1, 0.4],
        max_iter: 50,
        gtol: 1e-8,
        xtol: 1e-10,
        limit: 1.0,
        curve: false,
    }
}

fn basis() -> Vec<C32> {
    let line = |f: f64, n: usize| C64::from_polar((-0.02 * n as f64).exp(), TAU * f * n as f64);
    [0.11, -0.07]
        .iter()
        .flat_map(|&f| (0..N).map(move |n| line(f, n) + line(f + 0.05, n) * 0.5))
        .map(|z| C32::new(z.re as f32, z.im as f32))
        .collect()
}

#[test]
fn the_normal_equations_are_the_derivatives_of_the_residual() {
    let window = Window {
        m: 128,
        first: -40,
        rows: 80,
        splines: 7,
        smooth: 0.3,
        ppm: 0.05,
    };
    for job in [job(None), job(Some(window))] {
        let table = table::build("test", &job, &basis()).unwrap();
        let t = LcmTable::of(&job, &table);
        let mut rows = Rows::new(&job);
        for (n, y) in rows.y.iter_mut().enumerate() {
            *y = C64::from_polar(1.0 / (1.0 + 0.1 * n as f64), 0.4 * n as f64 + 0.3);
        }
        let mut x = vec![0.0; job.unknowns()];
        rows.start(&job, &t, &mut x);
        let slope = if job.window.is_some() { 0.2 } else { 0.0 };
        x[..8].copy_from_slice(&[0.8, 0.5, 1.5, -2.0, 4.0, 7.0, 0.6, slope]);
        (8..x.len()).for_each(|j| x[j] = 0.02 * (j * j % 7) as f64);
        let q = x.len();
        let mut at = Normal::new(q);
        let mut value = |x: &[f64], at: &mut Normal| {
            rows.assemble(&job, &t, x, at);
            let data = (at.rr, at.g.clone());
            penalties(&job, x, at);
            data
        };
        let (rr, g) = value(&x, &mut at);
        assert!(rr > 0.0);
        let mut other = Normal::new(q);
        for j in 0..q {
            if j == 7 && job.window.is_none() {
                continue;
            }
            let step = 1e-4;
            let (mut up, mut down) = (x.clone(), x.clone());
            up[j] += step;
            down[j] -= step;
            let (high, low) = (value(&up, &mut other).0, value(&down, &mut other).0);
            let slope = (high - low) / (4.0 * step);
            assert!((slope - g[j]).abs() < 1e-6 * rr, "{j}: {slope} {}", g[j]);
        }
    }
}
