//! `jsense`: image and polynomial coil maps by alternating least squares (Ying and Sheng 2007):
//! the image by CG with the maps fixed, then each coil's polynomial coefficients with the image
//! fixed, one Gram matrix for all coils. The fit is the k-space methods' ridge solve over the
//! columns `[M F(x phi_p) | y_c]`, the maps their point-wise product with the basis. The first
//! maps are relative to the coil sum's phase.

use super::super::algo::cg::Cg;
use super::super::algo::irgnm::IRGNM;
use super::super::algo::stop::Rule;
use super::super::kspace::calib::{Calib, Systems, Uploaded};
use super::super::kspace::geometry::Block;
use super::super::meta::*;
use super::super::methods::{Inputs, Record, Stat};
use super::super::params::{Default, Must, ParamSpec, Params};
use super::super::space::{C32, Coils, Grid, Lead, Op, num, per, status};
use super::nlinv::{self, EXIT, no_maps};
use crate::core::error::{Error, Result};
use crate::sample::args::Ty;

const FIT: &[ParamSpec] = &[
    ParamSpec {
        name: "poly_order",
        ty: Ty::Int,
        default: Default::Int(5),
        must: Must::AtLeast(0.0),
        doc: "Total degree of the Legendre polynomials of each coil map, at most 8.",
    },
    ParamSpec {
        name: "outer_iterations",
        ty: Ty::Int,
        default: Default::Int(8),
        must: Must::AtLeast(1.0),
        doc: "Image steps; a map fit comes between two of them.",
    },
    ParamSpec {
        name: "centre",
        ty: Ty::Int,
        default: Default::Int(24),
        must: Must::AtLeast(2.0),
        doc: "Width of the central k-space block the first maps are made from.",
    },
    ParamSpec {
        name: "map_ridge",
        ty: Ty::Number,
        default: Default::Number(1e-7),
        must: Must::Above(0.0),
        doc: "Ridge of the coefficient fit, relative to the norm of its normal matrix.",
    },
    ParamSpec {
        name: "cg_iter",
        ty: Ty::Int,
        default: Default::Int(8),
        must: Must::AtLeast(1.0),
        doc: "Most CG iterations of one image step, warm started.",
    },
    ParamSpec {
        name: "cg_tol",
        ty: Ty::Number,
        default: Default::Number(1e-4),
        must: Must::AtLeast(0.0),
        doc: "An image step ends at this residual relative to its right-hand side.",
    },
];

pub static META: SolverMeta = SolverMeta {
    name: "jsense",
    doc: "Joint image and coil-map estimation with maps polynomial in the pixel position, by \
          alternating least squares. Needs a sampled centre.",
    citation: "Ying and Sheng, Magn Reson Med 57:1196 (2007)",
    operator: "sense_cartesian",
    algorithm: IRGNM,
    tier: 3,
    params: &[FIT, EXIT],
    refuse: |s, p| {
        no_maps(s.maps)?;
        let order = p.count("poly_order")?;
        if order > 8 {
            return Err(Error::Value(format!(
                "jsense: poly_order must be at most 8, got {order}"
            )));
        }
        Ok(())
    },
    ..nlinv::META
};

/// `P_n(t)` for `n = 0..=order`.
fn legendre(t: f64, order: usize) -> Vec<f64> {
    let mut p = vec![1.0, t];
    for n in 1..order {
        let k = n as f64;
        p.push(((2.0 * k + 1.0) * t * p[n] - k * p[n - 1]) / (k + 1.0));
    }
    p.truncate(order + 1);
    p
}

/// The products `P_a(u) P_b(v)`, `a + b <= order`, over the plane, `u, v` in `[-1, 1)`.
fn basis(g: &Grid, order: usize) -> Vec<Vec<C32>> {
    let at = |i: usize, n: usize| legendre(2.0 * i as f64 / n as f64 - 1.0, order);
    let rows: Vec<_> = (0..g.h).map(|i| at(i, g.h)).collect();
    let cols: Vec<_> = (0..g.w).map(|j| at(j, g.w)).collect();
    (0..=order)
        .flat_map(|a| (0..=order - a).map(move |b| (a, b)))
        .map(|(a, b)| {
            (0..g.plane())
                .map(|e| C32::new((rows[e / g.w][a] * cols[e % g.w][b]) as f32, 0.0))
                .collect()
        })
        .collect()
}

pub fn run<S: super::super::Backend>(
    s: &S,
    i: Inputs<S>,
    p: &Params,
    out: &mut [S::Vector],
    rec: &Record<S>,
) -> Result<()> {
    let g = i.coils.grid;
    let (hw, data, coils) = (g.plane(), i.coils.data(), i.coils.coils);
    let plane = (g.h, g.w);
    let (mask, lead) = i.mask;
    // One set of maps per item, as fitted.
    let dims = Coils {
        sets: 1,
        maps: Lead {
            items: g.items,
            frames: 1,
        },
        ..i.coils
    };
    let phi = basis(&g, p.count("poly_order")?);
    let terms = phi.len();
    let columns = terms + coils;

    // The data with the mask's square roots on, and with the whole weights.
    let mut y = s.vector(data)?;
    s.copy(i.y.kspace()?, &mut y)?;
    s.weigh(&dims, (&mask, lead), &mut y)?;
    let mut twice = s.vector(data)?;
    s.copy(&y, &mut twice)?;
    s.weigh(&dims, (&mask, lead), &mut twice)?;
    let order = s.dft_order((&mask, lead), plane, true)?;

    let mut work = s.vector(data)?;
    let mut scratch = s.vector(data)?;
    let mut maps = s.vector(data)?;
    let mut power = s.vector(hw)?;
    // First maps: the coil images of the central block over their root-sum-of-squares.
    let centre = p.count("centre")?;
    let inside = |k: usize, n: usize| k + centre / 2 >= n / 2 && k < n / 2 + centre.div_ceil(2);
    let window: Vec<f32> = (0..hw)
        .map(|e| f32::from(u8::from(inside(e / g.w, g.h) && inside(e % g.w, g.w))))
        .collect();
    let window = s.weights(&window)?;
    let mut low = s.vector(data)?;
    s.copy(&twice, &mut low)?;
    s.weigh(&dims, (&window, Lead::ONE), &mut low)?;
    s.fft2c(plane, true, &mut low, &mut scratch)?;
    s.copy(&low, &mut maps)?;
    s.combine(&dims, &maps, &maps, &mut power)?;
    s.rss(&power, true, &mut maps)?;
    // Their phases relative to the coil sum's: the object's phase goes to the image, since the
    // polynomials cannot follow it.
    s.fill(1.0, &mut work)?;
    let (mut sum, mut turn) = (s.vector(hw)?, s.vector(hw)?);
    s.combine(&dims, &work, &low, &mut sum)?;
    s.conj(&sum, &mut turn)?;
    s.expand(&dims, &maps, &turn, &mut work)?;
    let single = Coils { coils: 1, ..dims };
    s.combine(&single, &sum, &sum, &mut power)?;
    s.rss(&power, true, &mut work)?;
    s.copy(&work, &mut maps)?;

    // The basis, once per item: as the maps of the image's expansion, and as the planes the
    // fitted coefficients multiply.
    let repeated: Vec<C32> = (0..g.items).flat_map(|_| phi.concat()).collect();
    let mut planes = s.vector(terms * hw)?;
    s.load(&repeated, &mut planes)?;
    let spread = Coils {
        coils: terms,
        ..dims
    };
    let calib = Calib {
        coils: columns,
        plane,
        window: (1, 1),
        block: Block {
            top: 0,
            left: 0,
            height: g.h,
            width: g.w,
        },
    };
    let mut sys = Systems::new(columns);
    sys.push(0..terms as u32, 0..columns as u32);
    let ids = Uploaded {
        start: s.indices(&sys.start)?,
        sources: s.indices(&sys.sources)?,
        targets: s.indices(&sys.targets)?,
    };
    let offsets = s.indices(&[0])?;
    let points = s.indices(&(0..hw as u32).collect::<Vec<_>>())?;
    let which = s.indices(&vec![0; hw])?;
    let mut gram_scratch = s.gram_scratch(&[calib])?;
    let mut solve_scratch = s.solve_scratch(std::slice::from_ref(&sys))?;
    let mut gram = s.wide(columns * columns)?;
    let mut weights = s.vector(sys.weights())?;
    let mut pairs = s.vector(columns * hw)?;
    let mut with_basis = s.vector(columns * hw)?;
    let mut fitted = s.vector(columns * hw)?;
    s.part((&planes, 0), (&mut with_basis, 0), terms * hw)?;
    let mut z = s.vector(terms * hw)?;
    let mut z_work = s.vector(terms * hw)?;

    let ridge = p.number("map_ridge")?;
    let rule = Rule {
        max_iter: p.count("cg_iter")?,
        tol: p.number("cg_tol")?,
        check_every: 1,
        early_exit: p.exits(S::HOST)?,
    }
    .checked()?;
    let (mut x, mut b) = (s.vector(hw)?, s.vector(hw)?);
    let mut cg = Cg::start(s, hw, rule, &mut |_, _, _| Ok(()), &b, (&x, true))?;
    cg.unreported();
    let outer = p.count("outer_iterations")?;
    let items = 0..g.items;
    for step in 0..outer {
        if step > 0 {
            // Coefficients of every coil from the columns [M F(x phi_p) | y_c].
            s.expand(&spread, &planes, &x, &mut z)?;
            s.fft2c(plane, false, &mut z, &mut z_work)?;
            s.weigh(&spread, (&mask, lead), &mut z)?;
            s.part((&z, 0), (&mut pairs, 0), terms * hw)?;
            s.part((&y, 0), (&mut pairs, terms * hw), data)?;
            s.calib_gram(&calib, items.clone(), &pairs, &mut gram_scratch, &mut gram)?;
            s.ridge_solve(
                (&sys, &ids),
                (columns, ridge),
                items.clone(),
                &gram,
                &mut solve_scratch,
                &mut weights,
            )?;
            s.interpolate_points(
                (columns, hw),
                (&sys, &ids),
                &offsets,
                (&points, &which, hw),
                items.clone(),
                &with_basis,
                &weights,
                &mut fitted,
            )?;
            s.part((&fitted, terms * hw), (&mut maps, 0), data)?;
        }
        s.copy(&twice, &mut work)?;
        s.fft2c(plane, true, &mut work, &mut scratch)?;
        s.combine(&dims, &maps, &work, &mut b)?;
        let mut apply = |s: &S, v: &S::Vector, out: &mut S::Vector| {
            s.gram(&dims, Some(&maps), (&order, lead), v, (&mut work, out))
        };
        cg.restart(s, &mut apply, &b, (&x, false))?;
        cg.advance(s, rule.max_iter, &mut apply, &mut x)?;
    }

    // ||M F(S x) - y|| / ||y||.
    s.expand(&dims, &maps, &x, &mut work)?;
    s.fft2c(plane, false, &mut work, &mut scratch)?;
    s.weigh(&dims, (&mask, lead), &mut work)?;
    s.axpby(num(-1.0), &y, num(1.0), &mut work)?;
    let res = rec.at(Stat::DataResidual);
    let norm = s.scalars(0.0)?;
    s.dot(&work, &work, res)?;
    s.dot(&y, &y, &norm)?;
    s.map(Op::Div, per(res), per(&norm), res)?;
    s.map(Op::Sqrt, per(res), num(0.0), res)?;

    let (image, coil_maps) = out.split_at_mut(1);
    let (image, coil_maps) = (&mut image[0], &mut coil_maps[0]);
    s.copy(&x, image)?;
    s.copy(&maps, coil_maps)?;
    s.combine(&dims, &maps, &maps, &mut power)?;
    s.rss(&power, false, image)?;
    s.rss(&power, true, coil_maps)?;
    rec.put(s, Stat::Status, num(status::MAX_ITER))?;
    rec.put(s, Stat::Iterations, num(outer as f64))
}
