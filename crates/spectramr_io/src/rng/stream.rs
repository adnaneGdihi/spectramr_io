//! A named random stream: Philox4x32-10 keyed by the derived seed, read through a counter so that
//! draw `i` of a kind is a pure function of (key, kind, i). Filling `[0, n)` at once or in any
//! chunks gives the same bytes, and no result depends on the thread that computes it.
//!
//! Counter layout: `[block_lo, block_hi, domain, sub]`. Every kind has its own `domain`, so two
//! kinds never read the same bits; the exception is `D_NORMAL_F32` and `draw::D_CDF`. Bulk kinds pack several draws per block (`sub = 0`):
//!
//! | kind | draw `i` reads | construction |
//! |---|---|---|
//! | `u32` | block `i/4`, word `i%4` | the word |
//! | `u64` | block `i/2`, words `2l, 2l+1` (`l = i%2`) | `w[2l] << 32 \| w[2l+1]` |
//! | `f32` uniform | as `u32`, own domain | `(w >> 8) * 2^-24`, in `[0, 1 - 2^-24]` |
//! | `f64` uniform | as `u64`, own domain | `(x >> 11) * 2^-53`, in `[0, 1 - 2^-53]` |
//! | `f64` normal | block `i/2`: `a`, `b` = its two `u64` | Box–Muller: `u1 = ((a>>11)+1) 2^-53` in `(0,1]`, `u2 = (b>>11) 2^-53`, `r = sqrt(-2 ln u1)`; draw `2k` = `r cos(2 pi u2)`, `2k+1` = `r sin(2 pi u2)` |
//! | `f32` normal | block `i/4`, own domain | the same in float32 on 24-bit words, 4 per block (`normal.rs`) |
//!
//! Both normals evaluate their own polynomials, so each is the same everywhere: the f64 one
//! fdlibm's (`normal64.rs`, `|z| <= 8.57`), the f32 one Cephes' (`|z| <= 5.77`). The two
//! precisions draw different variates.
//! Kinds that consume a variable number of words (bounded integers, permutations, weighted
//! sampling) read a sub-stream `[i_lo, i_hi, domain, j]`, `j = 0, 1, ...`: see `draw.rs`.

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par;
use super::super::kernels::philox::philox4x32_10;
use super::normal::{BATCH, philox_batch};
#[cfg(test)]
use super::seed::{Item, derive_seed};
use super::{normal, normal64};
use multiversion::multiversion;

pub(super) const D_U32: u32 = 1;
pub(super) const D_U64: u32 = 2;
pub(super) const D_F32: u32 = 3;
pub(super) const D_F64: u32 = 4;
pub(super) const D_NORMAL: u32 = 5;
// Shares 9 with `draw::D_CDF`: renumbering moves published draws, so no stream may draw both
// (`tests_domains.rs`).
pub(super) const D_NORMAL_F32: u32 = 9;

const TWO_M24: f32 = 1.0 / (1u32 << 24) as f32;
const TWO_M53: f64 = 1.0 / (1u64 << 53) as f64;

/// One named stream; it holds only the key, so it is `Copy` and shareable across threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stream {
    seed: u64,
}

impl Stream {
    /// The stream `name` under `root` with `scope`, keyed by [`derive_seed`].
    #[cfg(test)]
    pub(super) fn new(root: Item<'_>, name: &str, scope: &[Item<'_>]) -> Result<Self> {
        Ok(Self::from_seed(derive_seed(root, name, scope)?))
    }

    /// Private to `rng` outside tests: a draw is keyed by a `DrawId` or by a scope.
    #[cfg(not(test))]
    pub(super) fn from_seed(seed: u64) -> Self {
        Self { seed }
    }

    #[cfg(test)]
    pub fn from_seed(seed: u64) -> Self {
        Self { seed }
    }

    /// A seed the owner already derived (Python's `SeedPlan`) or a stage's declared `seed` option;
    /// each user is listed in `tests/architecture/test_native_stream_seeds.py`.
    pub fn from_owner_seed(seed: u64) -> Self {
        Self { seed }
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    pub(super) fn block(&self, domain: u32, block: u64, sub: u32) -> [u32; 4] {
        let key = [self.seed as u32, (self.seed >> 32) as u32];
        philox4x32_10([block as u32, (block >> 32) as u32, domain, sub], key)
    }

    /// `out[k]` = `pick(decode(block), lane)` for draw `start + k`, `per` draws per block; each
    /// block is generated and decoded once.
    fn fill<D: Copy, T>(
        &self,
        domain: u32,
        per: u64,
        start: u64,
        out: &mut [T],
        decode: impl Fn(&[u32; 4]) -> D,
        pick: impl Fn(&D, usize) -> T,
    ) -> Result<()> {
        end_of(start, out.len())?;
        let mut cached: Option<(u64, D)> = None;
        for (k, o) in out.iter_mut().enumerate() {
            let i = start + k as u64;
            let b = i / per;
            let d = match cached {
                Some((cb, d)) if cb == b => d,
                _ => {
                    let d = decode(&self.block(domain, b, 0));
                    cached = Some((b, d));
                    d
                }
            };
            *o = pick(&d, (i % per) as usize);
        }
        Ok(())
    }

    pub fn fill_u32(&self, start: u64, out: &mut [u32]) -> Result<()> {
        self.fill(D_U32, 4, start, out, |w| *w, |w, l| w[l])
    }

    pub fn fill_u64(&self, start: u64, out: &mut [u64]) -> Result<()> {
        self.fill(D_U64, 2, start, out, |w| *w, pair)
    }

    /// Uniform in `[0, 1)` with 24 random bits.
    pub fn fill_uniform_f32(&self, start: u64, out: &mut [f32]) -> Result<()> {
        end_of(start, out.len())?;
        let head = ((4 - start % 4) % 4).min(out.len() as u64);
        let (first, rest) = out.split_at_mut(head as usize);
        let (batches, last) = rest.as_chunks_mut::<{ 4 * BATCH }>();
        let one = |at, out: &mut [f32]| {
            self.fill(
                D_F32,
                4,
                at,
                out,
                |w| *w,
                |w, l| (w[l] >> 8) as f32 * TWO_M24,
            )
        };
        one(start, first)?;
        let key = [self.seed as u32, (self.seed >> 32) as u32];
        let (mut at, mut w) = (start + head, [[0u32; BATCH]; 4]);
        for z in batches {
            philox_batch(key, D_F32, at / 4, &mut w);
            uniforms(&w, z);
            at += 4 * BATCH as u64;
        }
        one(at, last)
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    pub fn fill_uniform_f64(&self, start: u64, out: &mut [f64]) -> Result<()> {
        self.fill(D_F64, 2, start, out, |w| *w, |w, l| unit53(pair(w, l)))
    }

    /// Standard normal (Box–Muller, both outputs used).
    pub fn fill_normal_f64(&self, start: u64, out: &mut [f64]) -> Result<()> {
        end_of(start, out.len())?;
        let key = [self.seed as u32, (self.seed >> 32) as u32];
        normal64::fill(key, D_NORMAL, start, out);
        Ok(())
    }

    /// [`Stream::fill_normal_f64`] on `threads`: a draw depends only on its counter, so the
    /// values are the serial fill's bit for bit.
    pub fn fill_normal_f64_threads(
        &self,
        start: u64,
        out: &mut [f64],
        threads: usize,
    ) -> Result<()> {
        end_of(start, out.len())?;
        let t = scoped_par::threads_for(std::mem::size_of_val(out), threads);
        scoped_par::try_for_each_run(out, 4096, t, |first, run| {
            self.fill_normal_f64(start + (first * 4096) as u64, run)
        })
    }

    /// Standard normal in float32 (`normal.rs`): its own domain and layout, not the f64 normal.
    pub fn fill_normal_f32(&self, start: u64, out: &mut [f32]) -> Result<()> {
        end_of(start, out.len())?;
        let key = [self.seed as u32, (self.seed >> 32) as u32];
        normal::fill(key, D_NORMAL_F32, start, out);
        Ok(())
    }
}

/// The float32 uniforms of one Philox batch, in draw order.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn uniforms(w: &[[u32; BATCH]; 4], out: &mut [f32; 4 * BATCH]) {
    for (j, o) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        for (o, w) in o.iter_mut().zip(w) {
            *o = (w[j] >> 8) as i32 as f32 * TWO_M24;
        }
    }
}

/// `start + len` as the end of a draw range, refused when it passes `u64::MAX`.
pub fn end_of(start: u64, len: usize) -> Result<u64> {
    u64::try_from(len)
        .ok()
        .and_then(|n| start.checked_add(n))
        .ok_or_else(|| {
            Error::Value(format!(
                "draw range {start} + {len} overflows the 64-bit counter"
            ))
        })
}

#[inline]
pub(super) fn pair(w: &[u32; 4], lane: usize) -> u64 {
    (u64::from(w[2 * lane]) << 32) | u64::from(w[2 * lane + 1])
}

#[inline]
pub(super) fn unit53(x: u64) -> f64 {
    (x >> 11) as f64 * TWO_M53
}

/// In `(0, 1]`: safe under `ln`.
#[inline]
pub(super) fn unit53_open0(x: u64) -> f64 {
    ((x >> 11) + 1) as f64 * TWO_M53
}
