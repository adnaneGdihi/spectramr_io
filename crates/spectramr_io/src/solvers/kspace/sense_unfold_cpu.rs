//! [`Ops`] of [`super::unfold`] on the host: `coils/sense.rs`, which folds along rows.

use super::sense_unfold::{Lattice, Ops};
use crate::coils::alias::AliasPlan;
use crate::coils::sense::Sense;
use crate::core::error::{Error, Result};
use crate::kernels::linalg::C64;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, CpuVector};
use std::ops::Range;

/// Each `(h, w)` plane of `x` with its axes exchanged when `columns`, else as it is.
fn folded<T: Copy + Default>(x: &[T], (h, w): (usize, usize), columns: bool) -> Vec<T> {
    let mut out = x.to_vec();
    if columns {
        for (o, p) in out.chunks_mut(h * w).zip(x.chunks(h * w)) {
            for (k, v) in o.iter_mut().enumerate() {
                *v = p[(k % h) * w + k / h];
            }
        }
    }
    out
}

impl Ops for CpuSpace<'_> {
    fn unfold(
        &self,
        l: &Lattice,
        items: Range<usize>,
        (maps, map_items): (&CpuVector, usize),
        aliased: &CpuVector,
        image: &mut CpuVector,
        g: &mut CpuVector,
    ) -> Result<()> {
        let (h, w) = l.plane;
        let (hw, block) = (h * w, l.coils * h * w);
        // Sense folds along rows: a column lattice is solved on the transposed planes.
        let (n, width) = if l.rows { (h, w) } else { (w, h) };
        let sense = Sense {
            plan: AliasPlan::new(n, l.r)?,
            coils: l.coils,
            w: width,
            psi_inv: None,
        };
        // exp(2 pi i q m / R) R: the phase of member m, and the 1 / R of the projection.
        let phase: Vec<C32> = (0..l.r)
            .map(|m| {
                let a = std::f64::consts::TAU * ((l.q * m) % l.r) as f64 / l.r as f64;
                C32::new((l.r as f64 * a.cos()) as f32, (l.r as f64 * a.sin()) as f32)
            })
            .collect();
        let (maps, aliased) = (maps.get(), aliased.get());
        let (image, g) = (image.get_mut()?, g.get_mut()?);
        for item in items {
            let at = if map_items == 1 { 0 } else { item };
            let e: Vec<C64> = folded(&maps[at * block..(at + 1) * block], (h, w), !l.rows)
                .iter()
                .map(|v| C64::new(f64::from(v.re), f64::from(v.im)))
                .collect();
            let y = folded(&aliased[item * block..(item + 1) * block], (h, w), !l.rows);
            let solved = sense
                .unfold_sets(&e, &y, self.threads())
                .map_err(|e| Error::Value(format!("sense_unfold: item {item}: {e}")))?;
            for (k, &(value, noise)) in solved.iter().enumerate().take(hw) {
                // The pixel of the folded plane, and which copy of the set it is.
                let (row, col) = (k / width, k % width);
                let to = if l.rows { k } else { col * w + row };
                let v = value * phase[row / (n / l.r)];
                image[item * hw + to] = v;
                g[item * hw + to] = C32::new(noise, 0.0);
            }
        }
        Ok(())
    }
}
