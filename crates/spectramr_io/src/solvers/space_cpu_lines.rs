//! The lines of a plane into the lanes of a register buffer and back (`space_cpu_tiles.rs`).

use super::super::super::space::C32;
use crate::kernels::fft::lanes::Cx;
use crate::kernels::simd::{Line, Vf, floats};

/// The start of one output plane, written by the threads that hold its lines.
#[derive(Clone, Copy)]
pub struct Shared(pub *mut C32);
// SAFETY: see the one use in `CpuSpace::normal`.
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Where `held` lines of `n` values lie in a plane.
#[derive(Clone, Copy)]
pub struct Lines {
    pub kind: Layout,
    pub n: usize,
    pub first: usize,
    pub held: usize,
}

#[derive(Clone, Copy)]
pub enum Layout {
    /// The rows from `first`, `w` elements apart.
    Rows(usize),
    /// The columns from `first` of rows `w` elements apart.
    Cols(usize),
}

impl Lines {
    /// Element of value `k` of line `l`.
    #[inline(always)]
    fn at(&self, k: usize, l: usize) -> usize {
        match self.kind {
            Layout::Rows(w) => (self.first + l) * w + k,
            Layout::Cols(w) => k * w + self.first + l,
        }
    }

    /// Values that move by whole registers.
    #[inline(always)]
    fn whole<V: Vf>(&self) -> usize {
        match self.kind {
            _ if self.held < V::L => 0,
            Layout::Cols(_) => self.n,
            Layout::Rows(_) => self.n - self.n % V::L,
        }
    }

    /// The lines of `plane` into the lanes of `z`; an unused lane is zero.
    #[inline(always)]
    pub fn gather<V: Vf>(&self, plane: &[C32], z: &mut [Line]) {
        assert!(self.held > 0 && self.at(self.n - 1, self.held - 1) < plane.len());
        let z = floats(z);
        assert_eq!(z.len(), 2 * V::L * self.n);
        let whole = self.whole::<V>();
        // SAFETY: `L` elements from value `k` of a line, or from one of the `L` lines at value `k`,
        // lie in `plane` as the last of all does; `k < n` in `z`.
        unsafe {
            let p = |k, l| plane.as_ptr().add(self.at(k, l)).cast::<f32>();
            let z = z.as_mut_ptr();
            if let Layout::Cols(_) = self.kind {
                for k in 0..whole {
                    let v = Cx::<V>::load(p(k, 0)).parts();
                    v.store(z.add(2 * V::L * k));
                }
            } else {
                for k in (0..whole).step_by(V::L) {
                    let (mut re, mut im) = ([V::splat(0.0); 16], [V::splat(0.0); 16]);
                    for l in 0..V::L {
                        Cx(re[l], im[l]) = Cx::load(p(k, l)).parts();
                    }
                    V::transpose(re.as_mut_ptr());
                    V::transpose(im.as_mut_ptr());
                    for l in 0..V::L {
                        Cx(re[l], im[l]).store(z.add(2 * V::L * (k + l)));
                    }
                }
            }
        }
        for (k, z) in z.chunks_mut(2 * V::L).enumerate().skip(whole) {
            z.fill(0.0);
            for l in 0..self.held {
                let v = plane[self.at(k, l)];
                (z[l], z[V::L + l]) = (v.re, v.im);
            }
        }
    }

    /// The inverse of [`Lines::gather`].
    ///
    /// # Safety
    /// These lines lie in the plane at `out`, and nothing else reads or writes them.
    #[inline(always)]
    pub unsafe fn scatter<V: Vf>(&self, z: &[Line], out: Shared) {
        assert_eq!(16 * z.len(), 2 * V::L * self.n);
        let z = z.as_ptr().cast::<f32>();
        let whole = self.whole::<V>();
        // SAFETY: the reverse of `gather`'s copies, on the caller's lines.
        unsafe {
            let p = |k, l| out.0.add(self.at(k, l));
            if let Layout::Cols(_) = self.kind {
                for k in 0..whole {
                    let v = Cx::<V>::load(z.add(2 * V::L * k)).pairs();
                    v.store(p(k, 0).cast());
                }
            } else {
                for k in (0..whole).step_by(V::L) {
                    let (mut re, mut im) = ([V::splat(0.0); 16], [V::splat(0.0); 16]);
                    for l in 0..V::L {
                        Cx(re[l], im[l]) = Cx::load(z.add(2 * V::L * (k + l)));
                    }
                    V::transpose(re.as_mut_ptr());
                    V::transpose(im.as_mut_ptr());
                    for l in 0..V::L {
                        Cx(re[l], im[l]).pairs().store(p(k, l).cast());
                    }
                }
            }
            for k in whole..self.n {
                for l in 0..self.held {
                    let v = z.add(2 * V::L * k + l);
                    *p(k, l) = C32::new(*v, *v.add(V::L));
                }
            }
        }
    }
}
