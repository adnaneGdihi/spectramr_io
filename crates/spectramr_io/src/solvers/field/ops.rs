//! What the lane needs from a backend beyond [`Space`], and the types its operations take.

use super::kernels;
use crate::core::error::Result;
use crate::solvers::space::{Coef, Lead, Space};

/// `(d, h, w)`.
pub type Dims = [usize; 3];

/// Which element of the source a destination element `q` of one axis reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Remap {
    /// Even extension about the half sample: `q < n ? q : 2 n - 1 - q`.
    Mirror,
    /// The source shifted by `pad`, zeros around it.
    Pad(Dims),
    /// The window of the source that starts at `pad`.
    Crop(Dims),
}

/// An elementwise map `y = f(x)`.
#[derive(Clone, Copy)]
pub enum Pixel<'a, S: Space> {
    Real,
    Imag,
    /// `exp(i k Re x)`.
    Phasor(f64),
    /// `x` where the weights are 0, else 0: the complement of a region.
    Outside(&'a S::Weights, Lead, usize),
    /// 1 where `x` is exactly 0, else 0.
    Zero,
    /// The same value in every element, from each item's scalar.
    Set(Coef<'a, S::Scalars>),
}

/// The monomial `z^a y^b x^c` on coordinates `linspace(-1, 1, n)` of each axis.
pub type Exps = [u32; 3];

/// The distinct products `m_i m_j`, `j <= i`, as monomials, and each pair's index in them row by
/// row: equal exponent sums are one moment.
pub(crate) fn products(terms: &[Exps]) -> (Vec<Exps>, Vec<usize>) {
    let mut distinct: Vec<Exps> = Vec::new();
    let pairs = (0..terms.len()).flat_map(|i| (0..=i).map(move |j| (i, j)));
    let of = pairs
        .map(|(i, j)| {
            let m = [0, 1, 2].map(|a| terms[i][a] + terms[j][a]);
            (distinct.iter().position(|&d| d == m)).unwrap_or_else(|| {
                distinct.push(m);
                distinct.len() - 1
            })
        })
        .collect();
    (distinct, of)
}

/// What this lane needs from a backend beyond [`Space`].
pub trait Ops: Space {
    /// `y[q] = x[p(q)]` for volumes of `from` and `to` in every item.
    fn remap(
        &self,
        mode: Remap,
        from: Dims,
        to: Dims,
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    fn pixel(&self, op: Pixel<Self>, x: &Self::Vector, y: &mut Self::Vector) -> Result<()>
    where
        Self: Sized;
    /// The weights of the filter `kind` over `dims`, in the DFT's order.
    fn kernel(&self, dims: Dims, kind: &kernels::Kernel) -> Result<Self::Weights>;
    /// The DFT of the ball of `members`, all within `radius` of the origin of the periodic `dims`,
    /// normalised to sum 1; real, for the ball is even. `scratch` has a volume of `dims`.
    fn ball(
        &self,
        dims: Dims,
        ball: (&[usize], [f64; 3], usize),
        scratch: &mut Self::Vector,
    ) -> Result<Self::Weights>;
    /// `x = DFT x` over every volume, unnormalised.
    fn spectrum(&self, dims: Dims, x: &mut Self::Vector) -> Result<()>;
    /// `x = IDFT(w x)` over every volume, normalised: the second half of [`Ops::vfilter`].
    fn weigh_back(&self, dims: Dims, w: &Self::Weights, x: &mut Self::Vector) -> Result<()>;
    /// `x = IDFT(w DFT x)` over every volume, `w` in the DFT's order.
    fn vfilter(&self, dims: Dims, w: &Self::Weights, x: &mut Self::Vector) -> Result<()> {
        self.spectrum(dims, x)?;
        self.weigh_back(dims, w, x)
    }
    /// `arg z` wrapped to `[-pi, pi)`, an f64 held in each complex64 element of `phi`.
    fn wrapped_arg(&self, z: &Self::Vector, phi: &mut Self::Vector) -> Result<()>;
    /// `y = D^T d`, `d` the wrapped forward differences of [`Ops::wrapped_arg`]'s `phi`, zero past
    /// the last sample of an axis.
    fn wrapped_div(&self, dims: Dims, phi: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// The number of faces of the lattice with a residue whose lowest corner each voxel is.
    fn residues(&self, dims: Dims, phi: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `y = Im(l conj(z / |z|))`: the Laplacian of the phase from that of the phasor.
    fn lap_phase(&self, z: &Self::Vector, l: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `y = exp(i (arg z - Re theta))`.
    fn mismatch(&self, z: &Self::Vector, theta: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// `theta = arg z + 2 pi round((theta + atan2(im, re) - arg z) / 2 pi)`.
    fn congruent(
        &self,
        z: &Self::Vector,
        offset: (&Self::Scalars, &Self::Scalars),
        theta: &mut Self::Vector,
    ) -> Result<()>;
    /// `y = field.re left.re + i left.re`.
    fn pack(&self, field: &Self::Vector, left: &Self::Vector, y: &mut Self::Vector) -> Result<()>;
    /// One radius of V-SHARP: `conv` holds `smv(field m) + i smv(m)`, `m` the mask. Where the
    /// sphere lies inside it (`smv(m) > inside`), a voxel still in `left` takes
    /// `field - smv(field m) / smv(m)` and leaves. `local` holds the values in its real part and 1
    /// where set in its imaginary one.
    fn vsharp_step(
        &self,
        conv: &Self::Vector,
        field: &Self::Vector,
        left: &mut Self::Vector,
        local: &mut Self::Vector,
        inside: f64,
    ) -> Result<()>;
    /// Per item, `g[i][j] = sum r^2 m_i m_j` (lower rows) and `c[i] = sum r^2 m_i x` over the
    /// monomials `terms`, `r` the weights.
    fn moments(
        &self,
        dims: Dims,
        terms: &[Exps],
        root: (&Self::Weights, Lead),
        x: &Self::Vector,
        sums: (&[Vec<Self::Scalars>], &[Self::Scalars]),
    ) -> Result<()>;
    /// Every scalar's items, one after another, by a single read; None while measuring.
    fn gather(&self, scalars: &[&Self::Scalars]) -> Result<Option<Vec<f64>>>;
    /// One value per item into `out`; nothing while measuring.
    fn put(&self, values: &[f64], out: &Self::Scalars) -> Result<()>;
    /// `x += c m_p`.
    fn add_monomial(
        &self,
        dims: Dims,
        exps: Exps,
        c: Coef<Self::Scalars>,
        x: &mut Self::Vector,
    ) -> Result<()>;
}
