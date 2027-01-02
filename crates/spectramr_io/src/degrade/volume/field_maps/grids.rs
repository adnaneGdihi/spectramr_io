//! The three smooth fields of the field axes, each kept as per-axis tables and evaluated a readout
//! row at a time: a weighted polynomial ([`Poly`]), plane waves ([`Waves`]) and a coarse Gaussian
//! grid upsampled as torch's `interpolate(mode="trilinear", align_corners=True)` ([`Upsampled`]).

use crate::degrade::C32;
use crate::kernels::interp::bilinear::{Tap, linear_taps};
use crate::kernels::math::sincos::sincos_f64;
use multiversion::multiversion;

/// A monomial `z^a y^b x^c` and its weight.
pub(crate) type Term = ([u8; 3], f32);

/// `sum_t coef[s, comp, t] (weight_t (z^a y^b x^c))` in term order, in the owner's float32 order.
pub(crate) struct Poly {
    pub axes: [Vec<f32>; 3],
    pub terms: Vec<Term>,
    pub comps: usize,
    /// `[B, comps, terms]`.
    pub coef: Vec<f32>,
}

/// `v^0 .. v^3` (`v^3 = (v v) v`, as torch's `pow`).
pub(super) fn powers(v: f32) -> [f32; 4] {
    [1.0, v, v * v, v * v * v]
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add_term(out: &mut [f32], c: f32, weight: f32, zy: f32, x: &[f32]) {
    for (o, &x) in out.iter_mut().zip(x) {
        *o += c * (weight * (zy * x));
    }
}

impl Poly {
    /// `x^0 .. x^3` along the readout, the one table [`Self::row`] reads.
    pub fn x_powers(&self) -> [Vec<f32>; 4] {
        std::array::from_fn(|e| self.axes[2].iter().map(|&x| powers(x)[e]).collect())
    }

    /// Component `comp` of sample `s` on row `(k, j)`.
    pub fn row(
        &self,
        xp: &[Vec<f32>; 4],
        (s, comp): (usize, usize),
        (k, j): (usize, usize),
        out: &mut [f32],
    ) {
        let n = self.terms.len();
        let coef = &self.coef[(s * self.comps + comp) * n..][..n];
        let (z, y) = (powers(self.axes[0][k]), powers(self.axes[1][j]));
        out.fill(0.0);
        for (&c, &([a, b, e], weight)) in coef.iter().zip(&self.terms) {
            let zy = z[a as usize] * y[b as usize];
            add_term(out, c, weight, zy, &xp[e as usize]);
        }
    }

    /// Each sample's mean over the grid (one component): exact per term, since a monomial's mean is
    /// the product of its axes' means.
    pub fn means(&self) -> Vec<f32> {
        let axis = |a: usize, e: u8| -> f64 {
            let v = &self.axes[a];
            v.iter()
                .map(|&q| f64::from(powers(q)[e as usize]))
                .sum::<f64>()
                / v.len() as f64
        };
        let mono: Vec<f64> = self
            .terms
            .iter()
            .map(|&([a, b, c], w)| f64::from(w) * axis(0, a) * axis(1, b) * axis(2, c))
            .collect();
        let sum = |c: &[f32]| c.iter().zip(&mono).map(|(&c, m)| f64::from(c) * m).sum();
        self.coef
            .chunks(mono.len())
            .map(|c| -> f64 { sum(c) })
            .map(|m| m as f32)
            .collect()
    }
}

/// `(sin, cos)` of each mode's per-axis angles `pi f r`, the phase added on the readout axis.
pub(crate) struct Waves {
    pub modes: usize,
    pub dims: [usize; 3],
    /// `[B, modes, D + H + W]`.
    pub tab: Vec<[f64; 2]>,
}

/// The `(sin, cos)` of `a + b` from theirs.
fn add([sa, ca]: [f64; 2], [sb, cb]: [f64; 2]) -> [f64; 2] {
    [sa * cb + ca * sb, ca * cb - sa * sb]
}

impl Waves {
    /// `modes` holds `(fz, fy, fx, phase)` per `(sample, mode)`.
    pub fn new(axes: &[Vec<f32>; 3], modes: &[[f32; 4]], per_sample: usize) -> Self {
        let pi = f64::from(std::f32::consts::PI);
        let dims = [axes[0].len(), axes[1].len(), axes[2].len()];
        let mut tab = Vec::with_capacity(modes.len() * dims.iter().sum::<usize>());
        for m in modes {
            for (a, axis) in axes.iter().enumerate() {
                let phase = if a == 2 { f64::from(m[3]) } else { 0.0 };
                tab.extend(axis.iter().map(|&r| {
                    let (s, c) = sincos_f64(pi * (f64::from(m[a]) * f64::from(r)) + phase);
                    [s, c]
                }));
            }
        }
        Self {
            modes: per_sample,
            dims,
            tab,
        }
    }

    /// Per mode of sample `s` on row `(k, j)`: the `(sin, cos)` of the `z + y` angle, of the
    /// `z - y` angle, and the readout's entries.
    pub fn rows(
        &self,
        s: usize,
        (k, j): (usize, usize),
    ) -> impl Iterator<Item = ([f64; 2], [f64; 2], &[[f64; 2]])> {
        let [d, h, w] = self.dims;
        let n = d + h + w;
        self.tab[s * self.modes * n..][..self.modes * n]
            .chunks(n)
            .map(move |t| {
                let (z, y) = (t[k], t[d + j]);
                (add(z, y), add(z, [-y[0], y[1]]), &t[d + h..])
            })
    }
}

/// A coarse grid upsampled to `(D, H, W)`: its readout interpolation is done here, so a voxel
/// reads four values of `rows` `[B, Dc, Hc, W]`.
pub(crate) struct Upsampled {
    pub rows: Vec<f32>,
    pub coarse: [usize; 2],
    pub w: usize,
    pub z: Vec<Tap<f32>>,
    pub y: Vec<Tap<f32>>,
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn blend(r: [&[f32]; 4], (a0, a1): (f32, f32), (b0, b1): (f32, f32), out: &mut [f32]) {
    let [p, q, s, t] = r;
    for (i, o) in out.iter_mut().enumerate() {
        let lo = p[i].mul_add(b0, q[i] * b1);
        let hi = s[i].mul_add(b0, t[i] * b1);
        *o = lo.mul_add(a0, hi * a1);
    }
}

impl Upsampled {
    /// `noise` holds `[B, Dc, Hc, Wc]` values.
    pub fn new(noise: &[f32], [dc, hc, wc]: [usize; 3], [d, h, w]: [usize; 3]) -> Self {
        let x = linear_taps::<f32>(wc, w, true);
        let rows = noise
            .chunks(wc)
            .flat_map(|r| x.iter().map(move |&(i, j, a, b)| r[i].mul_add(a, r[j] * b)))
            .collect();
        Self {
            rows,
            coarse: [dc, hc],
            w,
            z: linear_taps(dc, d, true),
            y: linear_taps(hc, h, true),
        }
    }

    pub fn row(&self, s: usize, (k, j): (usize, usize), out: &mut [f32]) {
        let ([dc, hc], w) = (self.coarse, self.w);
        let (z0, z1, a0, a1) = self.z[k];
        let (y0, y1, b0, b1) = self.y[j];
        let at = |z: usize, y: usize| &self.rows[((s * dc + z) * hc + y) * w..][..w];
        let r = [at(z0, y0), at(z0, y1), at(z1, y0), at(z1, y1)];
        blend(r, (a0, a1), (b0, b1), out);
    }
}

/// `(cos p, sin p) g`.
pub(super) fn phasor(p: f32, g: f32) -> C32 {
    let (s, c) = crate::kernels::math::sincos::sincos_f32(p);
    C32::new(c * g, s * g)
}
