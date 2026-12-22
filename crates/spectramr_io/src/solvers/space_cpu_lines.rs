//! One thread's part of the fused normal operator (`space_cpu_gram.rs`): the lines it holds, from
//! the image through the coils and back.

use super::super::super::cpu_loops as lp;
use super::super::super::space::{C32, Coils};
use super::Kind;
use crate::kernels::fft::FftReal;
use rustfft::{Fft, FftDirection};
use std::sync::Arc;

/// Columns transformed together.
pub const TILE: usize = 8;

pub struct Pair {
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
}

impl Pair {
    pub fn new(n: usize) -> Self {
        Pair {
            fwd: f32::plan(n, FftDirection::Forward),
            inv: f32::plan(n, FftDirection::Inverse),
        }
    }

    fn scratch(&self) -> Vec<C32> {
        let len = (self.fwd.get_inplace_scratch_len()).max(self.inv.get_inplace_scratch_len());
        vec![C32::default(); len]
    }
}

/// The planes one output plane reads: `(sets, coils, h, w)` maps, `(sets, h, w)` image, weights.
#[derive(Clone, Copy)]
pub struct Planes<'a> {
    pub maps: Option<&'a [C32]>,
    pub x: &'a [C32],
    pub w: &'a [f32],
    pub kind: Kind,
}

/// The start of one output plane, written by the threads that hold its lines.
#[derive(Clone, Copy)]
pub struct Shared(pub *mut C32);
// SAFETY: see the one use in `CpuSpace::normal`.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// One thread's lines.
pub struct Buffers<'p> {
    rows: &'p Pair,
    cols: &'p Pair,
    line: Vec<C32>,
    /// A tile of the maps and of the image, transposed.
    s: Vec<C32>,
    x: Vec<C32>,
    /// `(sets, line)` sums.
    pub acc: Vec<C32>,
    weight: Vec<f32>,
    scratch: Vec<C32>,
}

impl<'p> Buffers<'p> {
    pub fn new(c: &Coils, rows: &'p Pair, cols: &'p Pair) -> Self {
        let len = c.grid.w.max(TILE * c.grid.h);
        let zero = |n: usize| vec![C32::default(); n];
        let scratch = if rows.scratch().len() > cols.scratch().len() {
            rows
        } else {
            cols
        }
        .scratch();
        Buffers {
            rows,
            cols,
            line: zero(len),
            s: zero(len),
            x: zero(c.sets * len),
            acc: zero(c.sets * len),
            weight: vec![0.0; len],
            scratch,
        }
    }

    /// Rows alike: the whole operator on image row `r`.
    pub fn row(&mut self, c: &Coils, p: &Planes, r: usize) {
        let (w, hw) = (c.grid.w, c.grid.plane());
        let scale = 1.0 / w as f32;
        (self.weight.iter_mut().zip(&p.w[..w])).for_each(|(o, v)| *o = v * scale);
        let at = |plane: usize| plane * hw + r * w..plane * hw + r * w + w;
        let line = &mut self.line[..w];
        for coil in 0..c.coils {
            match p.maps {
                Some(s) => (0..c.sets).for_each(|m| {
                    lp::expand(m == 0, &s[at(m * c.coils + coil)], &p.x[at(m)], line);
                }),
                None => line.copy_from_slice(&p.x[at(0)]),
            }
            self.rows.fwd.process_with_scratch(line, &mut self.scratch);
            lp::weigh(line, &self.weight[..w]);
            self.rows.inv.process_with_scratch(line, &mut self.scratch);
            for m in 0..c.sets {
                let acc = &mut self.acc[m * w..][..w];
                match p.maps {
                    Some(s) => lp::add_conj(&s[at(m * c.coils + coil)], line, acc),
                    None => acc.copy_from_slice(line),
                }
            }
        }
    }

    /// Columns alike: the whole operator on `n` image columns from `first`, transposed.
    pub fn tile(&mut self, c: &Coils, p: &Planes, (first, n): (usize, usize)) {
        let (h, w, hw) = (c.grid.h, c.grid.w, c.grid.plane());
        let len = n * h;
        let scale = 1.0 / h as f32;
        for (k, o) in self.weight[..len].iter_mut().enumerate() {
            *o = p.w[k % h * w] * scale;
        }
        for m in 0..c.sets {
            lp::gather(
                &p.x[m * hw..][..hw],
                (h, w),
                first,
                &mut self.x[m * len..][..len],
            );
        }
        let line = &mut self.line[..len];
        for coil in 0..c.coils {
            for m in 0..c.sets {
                let x = &self.x[m * len..][..len];
                match p.maps {
                    Some(s) => {
                        let s = &s[(m * c.coils + coil) * hw..][..hw];
                        lp::gather(s, (h, w), first, &mut self.s[..len]);
                        lp::expand(m == 0, &self.s[..len], x, line);
                    }
                    None => line.copy_from_slice(x),
                }
            }
            self.cols.fwd.process_with_scratch(line, &mut self.scratch);
            lp::weigh(line, &self.weight[..len]);
            self.cols.inv.process_with_scratch(line, &mut self.scratch);
            for m in 0..c.sets {
                let acc = &mut self.acc[m * len..][..len];
                match p.maps {
                    Some(s) => {
                        // One set's maps are still there from the way in.
                        if c.sets > 1 {
                            let s = &s[(m * c.coils + coil) * hw..][..hw];
                            lp::gather(s, (h, w), first, &mut self.s[..len]);
                        }
                        lp::add_conj(&self.s[..len], line, acc);
                    }
                    None => acc.copy_from_slice(line),
                }
            }
        }
    }

    /// Any weights: `F_h^-1 W F S x` of one coil into its plane, all but the way back along rows.
    pub fn coil(&mut self, c: &Coils, p: &Planes, coil: usize, y: &mut [C32]) {
        let (h, w, hw) = (c.grid.h, c.grid.w, c.grid.plane());
        for (r, row) in y.chunks_mut(w).enumerate() {
            let at = |plane: usize| plane * hw + r * w..plane * hw + r * w + w;
            match p.maps {
                Some(s) => (0..c.sets).for_each(|m| {
                    lp::expand(m == 0, &s[at(m * c.coils + coil)], &p.x[at(m)], row);
                }),
                None => row.copy_from_slice(&p.x[at(0)]),
            }
            self.rows.fwd.process_with_scratch(row, &mut self.scratch);
        }
        let scale = 1.0 / hw as f32;
        for first in (0..w).step_by(TILE) {
            let len = TILE.min(w - first) * h;
            let line = &mut self.line[..len];
            lp::gather(y, (h, w), first, line);
            self.cols.fwd.process_with_scratch(line, &mut self.scratch);
            lp::weigh_across(line, p.w, (h, w), first, scale);
            self.cols.inv.process_with_scratch(line, &mut self.scratch);
            lp::scatter(line, y, (h, w), first);
        }
    }

    /// The way back along row `r` of every coil image, combined.
    pub fn back(&mut self, c: &Coils, p: &Planes, y: &[C32], r: usize) {
        let (w, hw) = (c.grid.w, c.grid.plane());
        let at = |plane: usize| plane * hw + r * w..plane * hw + r * w + w;
        let line = &mut self.line[..w];
        for coil in 0..c.coils {
            line.copy_from_slice(&y[at(coil)]);
            self.rows.inv.process_with_scratch(line, &mut self.scratch);
            for m in 0..c.sets {
                let acc = &mut self.acc[m * w..][..w];
                match p.maps {
                    Some(s) => lp::add_conj(&s[at(m * c.coils + coil)], line, acc),
                    None => acc.copy_from_slice(line),
                }
            }
        }
    }

    /// The sums into `n` lines from `first` of the `(sets, h, w)` output at `out`.
    ///
    /// # Safety
    /// `out` is valid for `sets h w` writes and nothing else reads or writes these lines.
    pub unsafe fn put(&self, c: &Coils, kind: Kind, (first, n): (usize, usize), out: Shared) {
        let (h, w, hw) = (c.grid.h, c.grid.w, c.grid.plane());
        for m in 0..c.sets {
            // SAFETY: plane `m` of the caller's `sets h w` elements.
            let plane = unsafe { out.0.add(m * hw) };
            if kind == Kind::Cols {
                let acc = &self.acc[m * n * h..][..n * h];
                for (e, v) in acc.iter().enumerate() {
                    // SAFETY: row `e % h < h`, column `first + e / h < first + n <= w`.
                    unsafe { *plane.add(e % h * w + first + e / h) = *v };
                }
            } else {
                // SAFETY: row `first < h` of the plane.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.acc[m * w..].as_ptr(),
                        plane.add(first * w),
                        w,
                    );
                }
            }
        }
    }
}
