//! Iterative GRAPPA: the kernels are fitted again on every measured sample, its sources being
//! measured or filled, and the missing samples are filled again from the measured ones.

use super::Ops;
use super::fitting::{Buffers, watch};
use super::grappa::offsets;
use super::grappa_apply::{Fit, Uploads};
use super::stencil::wrap;
use crate::core::error::Result;
use crate::solvers::methods::{Record, Stat};
use crate::solvers::params::Params;
use crate::solvers::space::{Coef, Coils, Op, neg, num, per};
use std::ops::Range;

/// The relative change at which an item stops, that of the ISMRM 2007 abstract.
const SETTLED: f64 = 5e-4;

/// The measured points whose whole window lies on the grid.
fn origins(mask: &[f32], (h, w): (usize, usize), (wh, ww): (usize, usize)) -> Vec<u32> {
    let inside =
        |v: usize, len: usize, k: usize| (k / 2..(len + k / 2 + 1).max(k) - k).contains(&v);
    (0..h * w)
        .filter(|&e| mask[e] != 0.0 && inside(e / w, h, wh) && inside(e % w, w, ww))
        .map(|e| e as u32)
        .collect()
}

/// One mask's fits with their uploads and the items they serve.
pub(super) type Fitted<I> = (Fit, Uploads<I>, Range<usize>);

/// What the refits read: the fits, their uploads and items, the masks and the data.
pub(super) struct Job<'a, S: Ops> {
    pub coils: Coils,
    pub fits: &'a [Fitted<S::Indices>],
    pub masks: &'a [f32],
    pub y: &'a S::Vector,
    pub lam: f64,
}

/// Up to `refits` rounds on `x`, which holds the first reconstruction. `state` ends as `converged`,
/// `max_iter` or `nonfinite`; an item only the damping brought to rest is `max_iter`.
pub(super) fn run<S: Ops>(
    s: &S,
    job: &Job<S>,
    p: &Params,
    (fit, values): (&mut Buffers<S>, &mut S::Vector),
    x: &mut S::Vector,
    (state, rec): (&S::Scalars, &Record<S>),
) -> Result<()> {
    let (shrink, c) = (p.number("refit_shrink")?, job.coils);
    let (plane, hw) = ((c.grid.h, c.grid.w), c.grid.plane());
    let mut windows = Vec::new();
    for (f, _, _) in job.fits {
        let seen = origins(&job.masks[f.mask * hw..][..hw], plane, f.calib.window);
        let columns: Vec<u32> = (offsets(f.calib.window, plane.1).iter())
            .flat_map(|&t| (0..c.coils).map(move |k| t.wrapping_add(wrap((k * hw) as isize))))
            .collect();
        windows.push((
            (s.indices(&seen)?, seen.len()),
            (s.indices(&columns)?, columns.len()),
        ));
    }
    let entries = windows.iter().map(|((_, r), (_, u))| r * u).max();
    let mut scratch = s.stencil_scratch(entries.unwrap_or(0))?;
    let mut next = s.vector(c.data())?;
    let (active, count) = (s.scalars(1.0)?, s.scalars(0.0)?);
    let (change, before) = (s.scalars(0.0)?, s.scalars(0.0)?);
    let (size, part) = (s.scalars(0.0)?, s.scalars(0.0)?);
    // The change of an item's last refit before its damping.
    let whole = s.scalars(0.0)?;
    for round in 0..p.count("refits")? {
        s.copy(x, &mut next)?;
        for ((f, up, items), ((at, rows), (columns, u))) in job.fits.iter().zip(&windows) {
            s.stencil_gram(
                (at, *rows),
                (columns, *u),
                items.clone(),
                x,
                &mut scratch,
                &mut fit.gram,
            )?;
            fit.solve_held(s, &f.calib, (&f.sys, &up.ids), items.clone(), job.lam)?;
            watch(s, &fit.weights, state)?;
            f.apply(
                s,
                up,
                items.clone(),
                (job.y, &fit.weights),
                values,
                (hw, &mut next),
            )?;
        }
        // F = |next - x| / |x|.
        s.dot_diff((&next, x), (&next, x), &change)?;
        s.dot(x, x, &size)?;
        s.map(Op::Div, per(&change), per(&size), &change)?;
        s.map(Op::Sqrt, per(&change), num(0.0), &change)?;
        s.map(Op::IsZero, per(&active), num(0.0), &size)?;
        s.map(Op::Gate, per(&whole), per(&size), &whole)?;
        s.map(Op::Gate, per(&change), per(&active), &size)?;
        s.map(Op::Add, per(&whole), per(&size), &whole)?;
        // The step min(1, shrink F_before / F), 0 for an item that has stopped.
        if round == 0 {
            s.map(Op::Add, num(1.0), num(0.0), &part)?;
        } else {
            let last = Coef {
                k: shrink,
                s: Some(&before),
            };
            s.map(Op::Div, last, per(&change), &part)?;
            s.map(Op::Min, per(&part), num(1.0), &part)?;
        }
        s.map(Op::Gate, per(&part), per(&active), &part)?;
        s.map(Op::Mul, per(&change), per(&part), &change)?;
        s.map(Op::Add, per(&count), per(&active), &count)?;
        s.map(Op::Sub, num(1.0), per(&part), &size)?;
        s.axpby(per(&part), &next, per(&size), x)?;
        // What an item that has stopped keeps is its last change.
        s.map(Op::Gate, per(&change), per(&active), &change)?;
        s.map(Op::IsZero, per(&active), num(0.0), &size)?;
        s.map(Op::Gate, per(&before), per(&size), &size)?;
        s.map(Op::Add, per(&change), per(&size), &before)?;
        s.map(Op::Gt, per(&before), num(SETTLED), &size)?;
        s.map(Op::Mul, per(&active), per(&size), &active)?;
    }
    rec.put(s, Stat::Residual, per(&whole))?;
    rec.put(s, Stat::Iterations, per(&count))?;
    // Not settled: converged becomes max_iter, nonfinite stays.
    s.map(Op::Gt, per(&whole), num(SETTLED), &part)?;
    s.map(Op::Claim, per(state), num(0.0), &size)?;
    s.map(Op::Gate, per(&part), per(&size), &size)?;
    s.map(Op::Add, per(state), neg(&size), state)
}

#[cfg(test)]
mod tests {
    use super::origins;

    #[test]
    fn only_measured_points_with_a_whole_window_are_fitted() {
        let (h, w) = (6, 8);
        let mask: Vec<f32> = (0..h * w)
            .map(|e| f32::from(u8::from(e % w % 2 == 0)))
            .collect();
        let got = origins(&mask, (h, w), (3, 5));
        let want: Vec<u32> = (1..5).flat_map(|i| [2, 4].map(|j| i * 8 + j)).collect();
        assert_eq!(got, want);
        assert!(origins(&mask, (h, w), (7, 5)).is_empty());
    }
}
