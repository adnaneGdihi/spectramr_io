//! Registers of `f32`, for the loops LLVM leaves scalar: a kernel is written once as a [`Job`] over
//! [`Vf`], and [`run`] takes it at the widest set the CPU has.
//!
//! A lane's arithmetic is the same at both x86 widths, so they give the same bits. The array
//! register, for every other CPU, has no fused multiply-add.

/// A cache line of `f32`, the unit buffers are made of, so that no register load is split.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(64))]
pub struct Line(pub [f32; 16]);

/// The elements of cache lines.
pub fn floats(x: &mut [Line]) -> &mut [f32] {
    // SAFETY: a `Line` is 16 `f32` without padding.
    unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), 16 * x.len()) }
}

/// A register of [`Vf::L`] lanes. An x86 one is only made inside [`run`], which checks the CPU.
pub trait Vf: Copy {
    const L: usize;
    /// # Safety
    /// `p` is valid for `L` reads.
    unsafe fn load(p: *const f32) -> Self;
    /// # Safety
    /// `p` is valid for `L` writes.
    unsafe fn store(self, p: *mut f32);
    fn splat(v: f32) -> Self;
    fn add(self, b: Self) -> Self;
    fn sub(self, b: Self) -> Self;
    fn mul(self, b: Self) -> Self;
    /// `self b + c`.
    fn madd(self, b: Self, c: Self) -> Self;
    /// `self b - c`.
    fn msub(self, b: Self, c: Self) -> Self;
    /// `c - self b`.
    fn nmadd(self, b: Self, c: Self) -> Self;
    /// The even and the odd elements of `self` then `b`.
    fn unzip(self, b: Self) -> (Self, Self);
    /// The inverse of [`Vf::unzip`].
    fn zip(self, b: Self) -> (Self, Self);
    /// Transposes the `L` registers at `r`.
    ///
    /// # Safety
    /// `r` is valid for `L` registers.
    #[inline(always)]
    unsafe fn transpose(r: *mut Self) {
        // Each round deals the two halves into one another; log2 L of them turn the index round.
        let mut t = [Self::splat(0.0); 16];
        let half = Self::L / 2;
        for _ in 0..Self::L.trailing_zeros() {
            for i in 0..half {
                // SAFETY: `i + half < L`, the caller's registers.
                (t[2 * i], t[2 * i + 1]) = unsafe { (*r.add(i)).zip(*r.add(i + half)) };
            }
            // SAFETY: as above, and `L <= 16`.
            unsafe { std::ptr::copy_nonoverlapping(t.as_ptr(), r, Self::L) };
        }
    }
}

/// A kernel over any register. `run`, and all it calls, is `#[inline(always)]`: only what is inlined
/// into [`run`]'s clones is compiled for their registers.
pub trait Job {
    fn run<V: Vf>(self);
}

impl Vf for [f32; 8] {
    const L: usize = 8;
    unsafe fn load(p: *const f32) -> Self {
        // SAFETY: the caller's.
        unsafe { p.cast::<Self>().read_unaligned() }
    }
    unsafe fn store(self, p: *mut f32) {
        // SAFETY: the caller's.
        unsafe { p.cast::<Self>().write_unaligned(self) }
    }
    fn splat(v: f32) -> Self {
        [v; 8]
    }
    fn add(self, b: Self) -> Self {
        std::array::from_fn(|l| self[l] + b[l])
    }
    fn sub(self, b: Self) -> Self {
        std::array::from_fn(|l| self[l] - b[l])
    }
    fn mul(self, b: Self) -> Self {
        std::array::from_fn(|l| self[l] * b[l])
    }
    fn madd(self, b: Self, c: Self) -> Self {
        self.mul(b).add(c)
    }
    fn msub(self, b: Self, c: Self) -> Self {
        self.mul(b).sub(c)
    }
    fn nmadd(self, b: Self, c: Self) -> Self {
        c.sub(self.mul(b))
    }
    fn unzip(self, b: Self) -> (Self, Self) {
        let at = |i: usize| if i < 8 { self[i] } else { b[i - 8] };
        (
            std::array::from_fn(|l| at(2 * l)),
            std::array::from_fn(|l| at(2 * l + 1)),
        )
    }
    fn zip(self, b: Self) -> (Self, Self) {
        let at = |i: usize| {
            if i.is_multiple_of(2) {
                self[i / 2]
            } else {
                b[i / 2]
            }
        };
        (std::array::from_fn(at), std::array::from_fn(|l| at(l + 8)))
    }
}

#[cfg(target_arch = "x86_64")]
#[path = "simd_x86.rs"]
mod x86;

/// The lanes [`run`] works in.
pub fn lanes() -> usize {
    #[cfg(target_arch = "x86_64")]
    if x86::wide() {
        return 16;
    }
    8
}

pub fn run(job: impl Job) {
    #[cfg(target_arch = "x86_64")]
    match () {
        // SAFETY: the CPU has the features, by each guard.
        () if x86::wide() => return unsafe { x86::at_512(job) },
        // SAFETY: as above.
        () if x86::narrow() => return unsafe { x86::at_256(job) },
        () => {}
    }
    job.run::<[f32; 8]>();
}

#[cfg(test)]
#[path = "tests_simd.rs"]
mod tests;
