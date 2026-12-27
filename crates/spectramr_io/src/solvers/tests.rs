//! Shared by the solver tests: small random problems and a dense solve that shares no code with
//! the solvers.

use super::check::{Shape, hard, solver};
use super::meta::Input;
use super::run_cpu::{Slices, solve};
use super::space::{C32, Coils, Given, Grid, Lead};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::rng::Stream;
use num_complex::Complex;

#[path = "tests_certificate.rs"]
pub(in crate::solvers) mod certificate;
#[path = "tests_certificate_splitting.rs"]
mod certificate_splitting;
#[path = "tests_gram.rs"]
mod gram;
#[path = "tests_honest.rs"]
mod honest;
#[path = "tests_inputs.rs"]
mod inputs;
#[path = "tests_methods.rs"]
mod methods;
#[path = "tests_nonlin.rs"]
mod nonlin;
#[path = "tests_norm.rs"]
mod norm_estimate;
#[path = "tests_ops.rs"]
mod ops;
#[path = "tests_refusals.rs"]
mod refusals;
#[path = "tests_state.rs"]
mod state;

pub type C64 = Complex<f64>;

pub fn wide(z: &C32) -> C64 {
    C64::new(f64::from(z.re), f64::from(z.im))
}

pub fn draw(seed: u64, n: usize) -> Vec<C32> {
    let mut v = vec![0f32; 2 * n];
    (Stream::from_owner_seed(seed).fill_normal_f32(0, &mut v)).unwrap();
    v.as_chunks::<2>()
        .0
        .iter()
        .map(|p| C32::new(p[0], p[1]))
        .collect()
}

/// `|<a, b>|`-style inner product, conjugate on `a`.
pub fn inner(a: &[C32], b: &[C32]) -> C64 {
    a.iter().zip(b).map(|(a, b)| wide(a).conj() * wide(b)).sum()
}

pub fn norm(a: &[C32]) -> f64 {
    inner(a, a).re.sqrt()
}

/// `||a - b|| / ||b||`.
pub fn off(a: &[C32], b: &[C32]) -> f64 {
    let d: Vec<C32> = a.iter().zip(b).map(|(a, b)| a - b).collect();
    norm(&d) / norm(b)
}

/// Random k-space, maps and a random mask with a full centre.
#[derive(Clone)]
pub struct Problem {
    pub c: Coils,
    pub y: Vec<C32>,
    pub maps: Vec<C32>,
    pub mask: Vec<f32>,
    pub lead: Lead,
}

pub const ONE: Lead = Lead {
    items: 1,
    frames: 1,
};

impl Problem {
    pub fn new((items, coils, sets): (usize, usize, usize), (h, w): (usize, usize)) -> Self {
        let lead = Lead { items, frames: 1 };
        let grid = Grid {
            items,
            frames: 1,
            h,
            w,
        };
        let c = Coils {
            grid,
            sets,
            coils,
            maps: lead,
        };
        let keep = draw(5, w);
        let mask = (0..h * w)
            .map(|e| {
                f32::from(u8::from(
                    keep[e % w].re > 0.0 || (e % w).abs_diff(w / 2) < 2,
                ))
            })
            .collect();
        Problem {
            y: draw(1, items * c.data()),
            maps: draw(2, c.maps_len()).iter().map(|z| z * 0.3).collect(),
            mask,
            lead: ONE,
            c,
        }
    }

    pub fn shape(&self) -> Shape {
        Shape {
            coils: self.c,
            mask: self.lead,
            maps: true,
            inputs: vec![Input::Mask],
            axes: vec![],
            arrays: vec![],
        }
    }

    pub fn slices(&self) -> Slices<'_> {
        Slices {
            y: Given::Kspace(&self.y),
            maps: Some(&self.maps),
            mask: &self.mask,
            x_init: None,
            x_ref: None,
            arrays: vec![],
        }
    }

    /// Item `i` on its own.
    pub fn item(&self, i: usize) -> Problem {
        let (n, m) = (self.c.data(), self.c.maps_len() / self.c.maps.items);
        let mut p = self.clone();
        p.c.grid.items = 1;
        p.c.maps.items = 1;
        p.y = self.y[i * n..(i + 1) * n].to_vec();
        p.maps = self.maps[i * m..(i + 1) * m].to_vec();
        p
    }

    /// The image and the record of `name`.
    pub fn solve(
        &self,
        name: &str,
        given: &[(&str, Meta)],
        threads: usize,
    ) -> Result<(Vec<C32>, Vec<f64>)> {
        let given: Vec<(String, Meta)> = given
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        let p = hard(solver(name)?, &self.shape(), &given)?;
        // Not zero: a solve must not read its output buffer.
        let mut x = vec![C32::new(f32::NAN, 1.0); self.c.grid.items * self.c.image()];
        let r = solve(
            name,
            &self.shape(),
            &p,
            &self.slices(),
            vec![&mut x],
            threads,
        )?;
        Ok((x, r))
    }

    /// The dense `A` of a one-item problem, row by row: `M F S` from the DFT's definition.
    pub fn dense(&self) -> Vec<Vec<C64>> {
        let Grid { h, w, .. } = self.c.grid;
        let n = h * w;
        let mut rows = Vec::new();
        let tau = std::f64::consts::TAU;
        for coil in 0..self.c.coils {
            for k in 0..n {
                let row = (0..self.c.sets * n).map(|e| {
                    let (set, r) = (e / n, e % n);
                    let turn = |k: usize, j: usize, n: usize| {
                        (k as f64 - (n / 2) as f64) * (j as f64 - (n / 2) as f64) / n as f64
                    };
                    let a = -tau * (turn(k / w, r / w, h) + turn(k % w, r % w, w));
                    let s = wide(&self.maps[(set * self.c.coils + coil) * n + r]);
                    C64::from_polar(f64::from(self.mask[k]) / (n as f64).sqrt(), a) * s
                });
                rows.push(row.collect());
            }
        }
        rows
    }
}

/// `x` of `(A^H A + mu I) x = A^H y` by Gaussian elimination with pivoting.
pub fn least_squares(a: &[Vec<C64>], y: &[C32], mu: f64) -> Vec<C32> {
    let n = a[0].len();
    let mut m: Vec<Vec<C64>> = (0..n)
        .map(|i| {
            let mut row: Vec<C64> = (0..n)
                .map(|j| a.iter().map(|r| r[i].conj() * r[j]).sum())
                .collect();
            row[i] += mu;
            row.push(a.iter().zip(y).map(|(r, y)| r[i].conj() * wide(y)).sum());
            row
        })
        .collect();
    for i in 0..n {
        let p = (i..n).max_by(|&a, &b| m[a][i].norm().total_cmp(&m[b][i].norm()));
        m.swap(i, p.unwrap());
        let pivot = m[i].clone();
        for r in (0..n).filter(|&r| r != i) {
            let f = m[r][i] / pivot[i];
            for (v, p) in m[r].iter_mut().zip(&pivot) {
                *v -= f * p;
            }
        }
    }
    (0..n)
        .map(|i| m[i][n] / m[i][i])
        .map(|z| C32::new(z.re as f32, z.im as f32))
        .collect()
}
