//! Orthogonal matching pursuit of every patch of an item. `sp_pursue` in `sparsity.cu` runs the
//! same steps in the same order.

use super::host::widen;
use super::{MAX_SPARSITY, Patches};
use crate::core::error::Result;
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::C32;

/// The squared distance of an atom from the span of those before it that counts as none, and the
/// squared correlation, over the patch's energy, that counts as none: float32 rounding of both.
const DEPENDENT: f64 = 1e-10;
const SILENT: f64 = 1e-12;
/// Patches gathered at a time.
const GROUP: usize = 64;

pub(super) struct Given<'a> {
    pub y: &'a [C32],
    pub corr: &'a [C32],
    pub gram: &'a [C64],
    pub floor: f64,
    pub sparsity: usize,
}

/// The atoms of one patch and their codes; `atom` is `u32::MAX` past the last.
#[derive(Clone, Copy)]
struct Code {
    atom: u32,
    value: C32,
}

const NONE: Code = Code {
    atom: u32::MAX,
    value: C32::new(0.0, 0.0),
};

/// `out[p * points..]` of the patch, one [`Code`] per step. `corr = D^H y`.
fn pursue(corr: &[C64], energy: f64, (gram, floor): (&[C64], f64), out: &mut [Code]) {
    let k = corr.len();
    let mut l = [[C64::default(); MAX_SPARSITY]; MAX_SPARSITY];
    let mut half = [C64::default(); MAX_SPARSITY];
    let mut code = [C64::default(); MAX_SPARSITY];
    let mut atoms = [0usize; MAX_SPARSITY];
    let (mut left, mut used) = (energy, 0);
    while used < out.len() && left > floor {
        let (mut best, mut size) = (0, -1.0);
        for a in (0..k).filter(|a| !atoms[..used].contains(a)) {
            let fit = (atoms[..used].iter().zip(&code)).map(|(&s, c)| gram[a * k + s] * c);
            let v = (corr[a] - fit.sum::<C64>()).norm_sqr();
            if v > size {
                (best, size) = (a, v);
            }
        }
        if size.is_nan() || size <= SILENT * energy {
            break;
        }
        // The next row of the Cholesky factor of the chosen atoms' Gram.
        let mut row = [C64::default(); MAX_SPARSITY];
        let mut pivot = gram[best * k + best].re;
        for j in 0..used {
            let done: C64 = (0..j).map(|i| row[i] * l[j][i].conj()).sum();
            row[j] = (gram[best * k + atoms[j]] - done) / l[j][j].re;
            pivot -= row[j].norm_sqr();
        }
        if pivot.is_nan() || pivot <= DEPENDENT {
            break;
        }
        let pivot = pivot.sqrt();
        let done: C64 = (0..used).map(|i| row[i] * half[i]).sum();
        half[used] = (corr[best] - done) / pivot;
        row[used] = C64::new(pivot, 0.0);
        (l[used], atoms[used]) = (row, best);
        left -= half[used].norm_sqr();
        used += 1;
        for j in (0..used).rev() {
            let done: C64 = (j + 1..used).map(|i| l[i][j].conj() * code[i]).sum();
            code[j] = (half[j] - done) / l[j][j].re;
        }
    }
    for (o, (a, c)) in out.iter_mut().zip(atoms.iter().zip(&code)).take(used) {
        *o = Code {
            atom: *a as u32,
            value: C32::new(c.re as f32, c.im as f32),
        };
    }
}

pub(super) fn run(g: &Patches, given: &Given, threads: usize, codes: &mut [C32]) -> Result<()> {
    let (n, k, m, steps) = (g.count(), g.atoms, g.pixels(), given.sparsity);
    let mut found = vec![NONE; n * steps];
    // The bytes that take as long to stream as a patch takes to code.
    let threads = threads_for(64 * n * k * steps, threads);
    try_for_each_run(&mut found, steps, threads, |first, run| -> Result<()> {
        let mut corr = vec![C64::default(); GROUP * k];
        for (b, run) in run.chunks_mut(GROUP * steps).enumerate() {
            let (at, len) = (first + b * GROUP, run.len() / steps);
            let mut energy = [0f64; GROUP];
            for p in 0..m {
                let row = &given.y[p * n + at..][..len];
                (energy.iter_mut().zip(row)).for_each(|(e, z)| *e += widen(*z).norm_sqr());
            }
            for a in 0..k {
                let row = &given.corr[a * n + at..][..len];
                (row.iter().enumerate()).for_each(|(i, z)| corr[i * k + a] = widen(*z));
            }
            for (i, out) in run.chunks_mut(steps).enumerate() {
                pursue(
                    &corr[i * k..][..k],
                    energy[i],
                    (given.gram, given.floor),
                    out,
                );
            }
        }
        Ok(())
    })?;
    codes.fill(C32::default());
    for (r, code) in found.chunks(steps).enumerate() {
        for c in code.iter().take_while(|c| c.atom != u32::MAX) {
            codes[c.atom as usize * n + r] = c.value;
        }
    }
    Ok(())
}
