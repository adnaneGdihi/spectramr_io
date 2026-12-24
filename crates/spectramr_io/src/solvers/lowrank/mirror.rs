//! What the LORAKS `S` matrix needs beyond the Hankel lifting. With `xv(k) = conj x(-k)`, Haldar's
//! real `S` matrix is the real form of `[H(x), H(xv)]`: its rank is that matrix's complex rank and
//! its projection is that matrix's, except at the windows that reach past the grid.
//!
//! `-k` is taken about the whole-sample k-space peak of the item, not the grid's centre: an echo
//! off centre is a linear phase that no window-sized filter undoes. A sample whose partner is off
//! the grid has a free value there (the latent half), never a wrapped one. The CUDA half is
//! `backend/cuda/solvers/lowrank_mirror.rs`.

use super::dense::{Dense, Hankel};
use super::shared::same;
use crate::core::error::{Error, Result};
use crate::kernels::linalg::C64;
use crate::solvers::kspace::geometry::block_about;
use crate::solvers::meta::{Limit, QualityReq};
use crate::solvers::methods::{Record, Stat};
use crate::solvers::space::{C32, Coils, Lead, Space, per};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector};

/// Where [`Mirror::peak`] writes the centre of every item: its row and its column.
pub type Centre<'a, S> = (&'a S, &'a S);

/// The share of an item's unmeasured samples whose mirror is off the grid: the S matrix puts no
/// phase constraint on them. Filled by the caller from the solve. The limit is not from SPEC.
pub const UNPARTNERED: QualityReq =
    QualityReq::new("unpartnered_share", Limit::AtMost(0.25), |_| f64::NAN);

/// What [`Mirror::peak`] writes as the row of an item whose largest energy several samples hold.
pub const TIED: f64 = -1.0;

/// What a method asks of the sample that becomes the centre.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Around {
    /// Its 8 neighbours are measured, so no larger one hides beside it.
    Measured,
    /// It lies two samples or more inside the fully sampled block around it.
    Block,
}

pub trait Mirror: Dense {
    /// The row and column of the largest coil-summed energy of `item` of `x`, into `centre`: the
    /// grid's centre where it has none, [`TIED`] where several samples hold it.
    fn peak(
        &self,
        g: &Hankel,
        x: &Self::Vector,
        item: usize,
        centre: Centre<Self::Scalars>,
    ) -> Result<()>;
    /// `xs` = `x` followed by `xv` in every item, `g` describing `x`. `x` holds a plane or two
    /// per item and coil, its first being k-space. Where `-k` is off the grid `xv` takes the
    /// second half of `latent`.
    fn stack(
        &self,
        g: &Hankel,
        centre: Centre<Self::Scalars>,
        x: &Self::Vector,
        latent: &Self::Vector,
        xs: &mut Self::Vector,
    ) -> Result<()>;
    /// Every matrix of `u` = the same pseudo-random entries in `[-1, 1)`, a function of the
    /// position alone: the start of a subspace iteration that has no previous vectors.
    fn seed_basis(&self, u: &mut Self::Mat) -> Result<()>;
    /// `out` from both halves of `zs`. An `out` as long as k-space takes the mean of the Hankel
    /// entries that held each sample. One twice as long takes the adjoint of [`Mirror::stack`]
    /// over 2: the same, then the latent values.
    fn fold(
        &self,
        g: &Hankel,
        centre: Centre<Self::Scalars>,
        zs: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
}

/// Finds the centre of every item's mirror in its measured samples of `y`, writes it to `centre`
/// and returns it, refusing a peak the mask cannot vouch for. An item without signal keeps the grid's
/// centre. `None` while a device run is only measuring.
pub fn centres<S: Mirror>(
    s: &S,
    method: &str,
    g: &Hankel,
    around: Around,
    (c, lead, geometry): (&Coils, Lead, &[f32]),
    y: &S::Vector,
    centre: Centre<S::Scalars>,
) -> Result<Option<Vec<(usize, usize)>>> {
    let plane = g.h * g.w;
    // Zeros and ones: a weighting of the samples would move their peak.
    let sampled: Vec<f32> = geometry.iter().map(|&v| f32::from(v != 0.0)).collect();
    let weights = s.weights(&sampled)?;
    let mut x = s.vector(c.data())?;
    s.copy(y, &mut x)?;
    s.weigh(c, (&weights, lead), &mut x)?;
    let masks: Vec<&[f32]> = geometry.chunks(plane).collect();
    for item in 0..s.items() {
        s.peak(g, &x, item, centre)?;
    }
    let energy = s.scalars(0.0)?;
    s.dot(&x, &x, &energy)?;
    let (Some(rows), Some(cols), Some(energy)) =
        (s.read(centre.0)?, s.read(centre.1)?, s.read(&energy)?)
    else {
        return Ok(None);
    };
    let found = (0..s.items()).map(|item| {
        let refused = |why: &str| {
            Err(Error::Value(format!(
                "{method}: item {item}: {why}; the mirrored k-space is taken about its peak"
            )))
        };
        if rows[item] == TIED {
            return refused(
                "several samples hold the largest energy, so it has no one k-space peak",
            );
        }
        let (r, q) = (rows[item] as usize, cols[item] as usize);
        // Blank or non-finite data have no peak to vouch for: their status says so.
        if !(energy[item] > 0.0 && energy[item].is_finite()) {
            return Ok((r, q));
        }
        let mask = masks[item % masks.len()];
        match around {
            Around::Measured => {
                let on = |i: usize, j: usize| i < g.h && j < g.w && mask[i * g.w + j] != 0.0;
                if r == 0 || q == 0 || !(r - 1..r + 2).all(|i| (q - 1..q + 2).all(|j| on(i, j))) {
                    return refused(
                        "the largest measured sample has a neighbour that is not measured, so \
                         the k-space peak may lie there: sample the centre fully",
                    );
                }
            }
            Around::Block => {
                let b = block_about(mask, (g.h, g.w), (5, 5), (r, q));
                let inside =
                    |k: usize, from: usize, len: usize| k >= from + 2 && k + 3 <= from + len;
                if !(inside(r, b.top, b.height) && inside(q, b.left, b.width)) {
                    return refused(&format!(
                        "the largest measured sample ({r}, {q}) is not two samples inside the \
                         fully sampled block around it (rows {}..{}, columns {}..{}), so the \
                         k-space peak may lie beside it: sample two lines on each side of it",
                        b.top,
                        b.top + b.height,
                        b.left,
                        b.left + b.width
                    ));
                }
            }
        }
        Ok((r, q))
    });
    found.collect::<Result<Vec<_>>>().map(Some)
}

/// Puts every item's centre, once found, and its [`UNPARTNERED`] share into `rec`.
pub fn report<S: Space>(
    s: &S,
    g: &Hankel,
    geometry: &[f32],
    found: Option<&[(usize, usize)]>,
    centre: Centre<S::Scalars>,
    rec: &Record<S>,
) -> Result<()> {
    let share = s.scalars(f64::NAN)?;
    if let Some(found) = found {
        let masks: Vec<&[f32]> = geometry.chunks(g.h * g.w).collect();
        let of = |(item, &centre): (usize, &(usize, usize))| {
            let mask = masks[item % masks.len()];
            let (mut alone, mut unmeasured) = (0usize, 0usize);
            for e in (0..mask.len()).filter(|&e| mask[e] == 0.0) {
                unmeasured += 1;
                alone += usize::from(opposite(g, centre, e / g.w, e % g.w).is_none());
            }
            alone as f64 / unmeasured.max(1) as f64
        };
        s.fill_scalars(
            &share,
            &found.iter().enumerate().map(of).collect::<Vec<_>>(),
        )?;
    }
    rec.put(s, Stat::MirrorRow, per(centre.0))?;
    rec.put(s, Stat::MirrorColumn, per(centre.1))?;
    rec.put(s, Stat::Unpartnered, per(&share))
}

impl Hankel {
    /// What [`Mirror::stack`] lifts: the coils and their mirrored conjugates.
    pub fn mirrored(&self) -> Hankel {
        Hankel {
            coils: 2 * self.coils,
            ..*self
        }
    }
}

/// Where `(r, q)` of an `(h, w)` plane lands when k-space is mirrored about `centre`, if on it.
pub(crate) fn opposite(
    g: &Hankel,
    centre: (usize, usize),
    r: usize,
    q: usize,
) -> Option<(usize, usize)> {
    let one = |c: usize, k: usize, n: usize| (2 * c).checked_sub(k).filter(|&m| m < n);
    Some((one(centre.0, r, g.h)?, one(centre.1, q, g.w)?))
}

/// The window positions that hold `(r, q)`.
fn held(g: &Hankel, r: usize, q: usize) -> usize {
    let one = |r: usize, n: usize, k: usize| (r + 1).min(k).min(n - r).min(n - k + 1);
    one(r, g.h, g.kernel.0) * one(q, g.w, g.kernel.1)
}

/// SplitMix64 of `i`, the top 53 bits as a number in `[-1, 1)`.
fn uniform(i: u64) -> f64 {
    let mut z = i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

impl Mirror for CpuSpace<'_> {
    fn seed_basis(&self, u: &mut Self::Mat) -> Result<()> {
        let size = u.size();
        for m in u.data.chunks_mut(size) {
            for (e, z) in (0u64..).zip(m) {
                *z = C64::new(uniform(2 * e), uniform(2 * e + 1));
            }
        }
        Ok(())
    }

    fn peak(
        &self,
        g: &Hankel,
        x: &CpuVector,
        item: usize,
        centre: Centre<CpuScalars>,
    ) -> Result<()> {
        let n = g.samples();
        let x = &x.get()[item * (x.get().len() / self.items())..][..n];
        let (mut top, mut at, mut tied) = (0.0_f64, (g.h / 2, g.w / 2), false);
        for r in 0..g.h {
            for q in 0..g.w {
                let e: f64 = (x.iter().skip(r * g.w + q).step_by(g.h * g.w))
                    .map(|z| f64::from(z.re).powi(2) + f64::from(z.im).powi(2))
                    .sum();
                if e > top && e.is_finite() {
                    (top, at, tied) = (e, (r, q), false);
                } else if e == top && top > 0.0 {
                    tied = true;
                }
            }
        }
        centre.0.put(item, if tied { TIED } else { at.0 as f64 });
        centre.1.put(item, at.1 as f64);
        Ok(())
    }

    fn stack(
        &self,
        g: &Hankel,
        centre: Centre<CpuScalars>,
        x: &CpuVector,
        latent: &CpuVector,
        xs: &mut CpuVector,
    ) -> Result<()> {
        let n = g.samples();
        let (x, latent, xs) = (x.get(), latent.get(), xs.get_mut()?);
        same("mirrored k-space", xs.len(), 2 * self.items() * n)?;
        for (item, xs) in xs.chunks_mut(2 * n).enumerate() {
            let x = &x[item * (x.len() / self.items())..][..n];
            let c = (centre.0.at(item) as usize, centre.1.at(item) as usize);
            let (own, other) = xs.split_at_mut(n);
            own.copy_from_slice(x);
            for (e, o) in other.iter_mut().enumerate() {
                let (k, r, q) = (e / (g.h * g.w), e / g.w % g.h, e % g.w);
                *o = match opposite(g, c, r, q) {
                    Some((mr, mq)) => x[(k * g.h + mr) * g.w + mq].conj(),
                    None => latent[(2 * item + 1) * n + e],
                };
            }
        }
        Ok(())
    }

    fn fold(
        &self,
        g: &Hankel,
        centre: Centre<CpuScalars>,
        zs: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let n = g.samples();
        let (zs, out) = (zs.get(), out.get_mut()?);
        let stride = out.len() / self.items();
        let adjoint = stride == 2 * n;
        same("folded k-space", out.len(), self.items() * stride)?;
        same("mirrored k-space", zs.len(), 2 * self.items() * n)?;
        for (item, (zs, out)) in zs.chunks(2 * n).zip(out.chunks_mut(stride)).enumerate() {
            let c = (centre.0.at(item) as usize, centre.1.at(item) as usize);
            for (e, o) in out.iter_mut().enumerate() {
                let (p, mirrored) = (e % n, e >= n);
                let (k, r, q) = (p / (g.h * g.w), p / g.w % g.h, p % g.w);
                *o = match opposite(g, c, r, q) {
                    Some(_) if mirrored => C32::default(),
                    Some((mr, mq)) => {
                        let (a, b) = (held(g, r, q) as f32, held(g, mr, mq) as f32);
                        let v: C32 = zs[n + (k * g.h + mr) * g.w + mq].conj();
                        (zs[p] * a + v * b) / (a + b)
                    }
                    None if adjoint => zs[e] * 0.5,
                    None => zs[p],
                };
            }
        }
        Ok(())
    }
}
