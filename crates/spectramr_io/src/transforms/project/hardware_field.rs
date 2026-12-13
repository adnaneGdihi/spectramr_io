//! The warp field of `HardwareUnwarp` (`data/transforms/hardware_unwarp.py`) at one point, in
//! float64: the gradient and Hessian of each degree block's harmonic polynomials
//! (`hardware_warp_commutator.py::evaluate_polynomial_{gradients,hessians}`), the field
//! `v = sum_blocks sum_b c_b grad_b` (`HarmonicGradientBasis.synthesize`), the six fixed-point
//! iterations `x <- r - v(x)` and `det(I + sum c_b H_b)`. The blocks (exponents and polynomial
//! coefficients) are built once at construction by `harmonic_basis.rs` from the owner's SVD null
//! space (the owner's MKL QR is node-dependent).
//! Equivalence: the owner's products and sums in float64, but its `matmul`/`einsum` sum in their
//! own order, so a point agrees to a few float64 ulps, far below the float32 sampling grid. The
//! powers `p[a] ** e` are taken once per point evaluation (the same `pow` values every monomial
//! read before), not three per monomial and table.

/// One degree block: monomial exponents `[n_mono][3]`, polynomial coefficients `[n_b][n_mono]`
/// (row-major) and the artefact's coefficients of its `n_b` fields.
#[derive(Clone, Debug)]
pub struct Block {
    pub exps: Vec<[u32; 3]>,
    pub poly: Vec<f64>,
    pub coeffs: Vec<f64>,
}

/// `_derivative`: the exponents and multipliers of `d/d axis` of each monomial.
fn derivative(exps: &[[u32; 3]], axis: usize) -> Vec<([u32; 3], f64)> {
    exps.iter()
        .map(|e| {
            let mut d = *e;
            d[axis] = d[axis].saturating_sub(1);
            (d, f64::from(e[axis]))
        })
        .collect()
}

/// A block's derivative tables: per axis (gradient) and per axis pair (Hessian), the monomial
/// exponents and multipliers, built once; `top` is the largest exponent among them.
#[derive(Clone, Debug)]
pub struct Tables {
    grad: Vec<[Terms; 3]>,
    hess: Vec<[[Terms; 3]; 3]>,
    top: usize,
}

/// One derivative's monomials: exponents and multiplier.
type Terms = Vec<([u32; 3], f64)>;

impl Tables {
    pub fn new(blocks: &[Block]) -> Self {
        let grad = blocks
            .iter()
            .map(|b| [0, 1, 2].map(|a| derivative(&b.exps, a)))
            .collect();
        let hess = blocks
            .iter()
            .map(|b| {
                [0, 1, 2].map(|i| {
                    let d1 = derivative(&b.exps, i);
                    let e1: Vec<[u32; 3]> = d1.iter().map(|(e, _)| *e).collect();
                    [0, 1, 2].map(|j| {
                        (derivative(&e1, j).into_iter().zip(&d1))
                            .map(|((e, mj), (_, mi))| (e, mi * mj))
                            .collect()
                    })
                })
            })
            .collect();
        let top = (blocks.iter().flat_map(|b| &b.exps).flatten())
            .max()
            .map_or(0, |&e| e as usize);
        Tables { grad, hess, top }
    }

    /// Block `b`'s twelve derivative tables in a device backend's order: the three gradient
    /// axes, then the Hessian row by row.
    pub(crate) fn derivatives(&self, b: usize) -> impl Iterator<Item = &[([u32; 3], f64)]> {
        let h = self.hess[b].iter().flatten();
        self.grad[b].iter().chain(h).map(Vec::as_slice)
    }

    /// The largest monomial exponent among the tables.
    pub(crate) fn top(&self) -> usize {
        self.top
    }
}

/// Per-thread buffers: the point's powers `p[a] ** e` and one table's monomial values.
#[derive(Default)]
pub struct Scratch {
    pw: [Vec<f64>; 3],
    vals: Vec<f64>,
}

impl Scratch {
    /// `pw[a][e] = p[a] ** e` by torch's float `pow`, once per point instead of per monomial.
    fn at(&mut self, t: &Tables, p: [f64; 3]) {
        for (pw, x) in self.pw.iter_mut().zip(p) {
            pw.clear();
            pw.extend((0..=t.top).map(|e| x.powf(e as f64)));
        }
    }
}

/// `prod(p ** e)` (the powers of [`Scratch::at`], then the product over the three axes in order).
#[inline(always)]
fn monomial(pw: &[Vec<f64>; 3], e: [u32; 3]) -> f64 {
    pw[0][e[0] as usize] * pw[1][e[1] as usize] * pw[2][e[2] as usize]
}

/// `sum_b c_b sum_m poly[b, m] (mult_m prod(p ** e_m))` for one derivative table at the point
/// of `s`'s powers.
fn contract(b: &Block, table: &[([u32; 3], f64)], s: &mut Scratch) -> f64 {
    let Scratch { pw, vals } = s;
    vals.clear();
    vals.extend(table.iter().map(|&(e, m)| monomial(pw, e) * m));
    let n_mono = vals.len();
    let mut acc = 0.0;
    for (k, &c) in b.coeffs.iter().enumerate() {
        let row = &b.poly[k * n_mono..(k + 1) * n_mono];
        let g = row.iter().zip(vals.iter()).fold(0.0, |s, (a, v)| s + a * v);
        acc += c * g;
    }
    acc
}

/// `synthesize(coeffs, p)`: the field at `p`, blocks added in degree order from zero.
pub fn field(blocks: &[Block], t: &Tables, p: [f64; 3], s: &mut Scratch) -> [f64; 3] {
    s.at(t, p);
    let mut out = [0.0; 3];
    for (b, g) in blocks.iter().zip(&t.grad) {
        for (o, ga) in out.iter_mut().zip(g) {
            *o += contract(b, ga, s);
        }
    }
    out
}

/// `observed_position`: `x` with `x + v(x) = r`, six fixed-point steps from `x = r`.
pub fn observed(blocks: &[Block], t: &Tables, r: [f64; 3], s: &mut Scratch) -> [f64; 3] {
    let mut x = r;
    for _ in 0..6 {
        let v = field(blocks, t, x, s);
        x = [r[0] - v[0], r[1] - v[1], r[2] - v[2]];
    }
    x
}

/// `det(I + sum_blocks sum_b c_b H_b(p))` by cofactors.
pub fn jacobian_det(blocks: &[Block], t: &Tables, p: [f64; 3], s: &mut Scratch) -> f64 {
    s.at(t, p);
    let mut g = [[0.0f64; 3]; 3];
    for (b, h) in blocks.iter().zip(&t.hess) {
        for (gi, hi) in g.iter_mut().zip(h) {
            for (gij, hij) in gi.iter_mut().zip(hi) {
                *gij += contract(b, hij, s);
            }
        }
    }
    for (i, row) in g.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    det3(&g)
}

/// The determinant of a 3x3 matrix by cofactors along the first row.
pub fn det3(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// The inverse of a 3x3 matrix by its adjugate; `None` when singular.
pub fn inv3(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let d = det3(m);
    if d == 0.0 || !d.is_finite() {
        return None;
    }
    let c =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0];
    Some([
        [c(1, 2, 1, 2) / d, -c(0, 2, 1, 2) / d, c(0, 1, 1, 2) / d],
        [-c(1, 2, 0, 2) / d, c(0, 2, 0, 2) / d, -c(0, 1, 0, 2) / d],
        [c(1, 2, 0, 1) / d, -c(0, 2, 0, 1) / d, c(0, 1, 0, 1) / d],
    ])
}
