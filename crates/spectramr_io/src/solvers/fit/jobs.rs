//! What each engine is asked to do, the same numbers on both backends.

/// Largest number of columns of a linear fit.
pub const MAX_P: usize = 8;

/// What the planes of a [`Linfit`] hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Rule {
    /// `c_0 .. c_{P-1}, residual, valid`: the real and imaginary parts fitted apart.
    Coefficients = 0,
    /// `t2, r2, s0, residual, valid` from `ln |y| = c_0 - c_1 t`.
    T2 = 1,
    /// `adc, s0, log_s0, residual, valid` from `ln |y| = c_0 - c_1 b`.
    Adc = 2,
}

/// `min_c || W^(1/2) (X c - z) ||^2` per voxel, `z = y` or `ln |y|`, by equilibrated normal
/// equations in float64.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Linfit {
    pub e: usize,
    pub p: usize,
    pub h_w: usize,
    pub rule: Rule,
    /// Weigh by the squared signal, else by 1.
    pub signal_weights: bool,
    /// Re-solves with the weights of the fitted signal.
    pub reweight: u32,
    /// `ln max(|y|, eps_abs + eps_rel max_e |y|)`.
    pub eps_abs: f64,
    pub eps_rel: f64,
    /// Echoes with `|y| < 3 floor` get weight 0.
    pub floor: f64,
}

impl Linfit {
    /// Planes of the output.
    pub fn planes(&self) -> usize {
        match self.rule {
            Rule::Coefficients => self.p + 2,
            Rule::T2 | Rule::Adc => 5,
        }
    }
}

/// Largest number of velocity directions.
pub const MAX_DIR: usize = 3;

/// The phase of each encoding against the first, the coils summed inside the angle: planes
/// `v_1 .. v_n, valid, magnitude, speed` with `v_d = scale_d angle(sum_c y_d conj y_0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phase {
    pub directions: usize,
    pub coils: usize,
    pub h_w: usize,
}

impl Phase {
    pub fn planes(&self) -> usize {
        self.directions + 3
    }
}

/// Largest number of samples of a separable fit.
pub const MAX_E: usize = 64;

/// What the planes of a [`Varpro`] hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VarproRule {
    /// `t1, a, b, inversion_efficiency, residual, valid`.
    T1 = 0,
    /// `r2star, t2star, s0, floor, residual, valid`.
    R2Star = 1,
}

/// `min_{T, a, b} || z - a - b exp(-t / T) ||^2` per voxel (`a = 0` without the constant): the
/// best of a grid of `T`, then golden sections around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Varpro {
    pub e: usize,
    pub h_w: usize,
    pub grid: usize,
    pub refine: u32,
    pub constant: bool,
    /// `z = |y|`.
    pub magnitude: bool,
    /// Also search the number of leading points (by time) whose sign is flipped.
    pub polarity: bool,
    pub look_locker: bool,
    /// Level of the identifiability tests; 1 disables them.
    pub alpha: f64,
    pub rule: VarproRule,
}

impl Varpro {
    pub fn planes(&self) -> usize {
        6
    }

    /// Residual degrees of freedom: the reals fitted to less the parameters, at least 1.
    pub fn dof(&self) -> f64 {
        let (n, c) = (self.e, usize::from(self.constant));
        let (n, p) = match self.magnitude {
            true => (n, c + 2),
            false => (2 * n, 2 * c + 3),
        };
        n.saturating_sub(p).max(1) as f64
    }

    /// `t[E]`, `order[E]`, `grid[G]`, the unit bases `(G, E)`.
    pub fn table_len(&self) -> usize {
        2 * self.e + self.grid * (1 + self.e)
    }
}

/// Largest number of samples of a fingerprint.
pub const MAX_T: usize = 4096;

/// How [`Match`] compresses before matching.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Compress {
    None,
    /// The `k` leading right singular vectors of the dictionary.
    Rank(usize),
    /// The fewest of them that keep this share of the energy.
    Energy(f64),
}

impl Compress {
    /// `K` and the kept share of the energy from the eigenvalues, ascending.
    pub fn rank(self, lam: &[f64]) -> (usize, f64) {
        let t = lam.len();
        let total: f64 = lam.iter().map(|l| l.max(0.0)).sum();
        let kept = |k: usize| lam[t - k..].iter().map(|l| l.max(0.0)).sum::<f64>() / total;
        let k = match self {
            Compress::None => t,
            Compress::Rank(k) => k,
            // Rounding leaves a full basis a hair below 1.
            Compress::Energy(e) => (1..t).find(|&k| kept(k) >= e).unwrap_or(t),
        };
        (k, kept(k))
    }
}

/// `argmax_n |<d_n, x_v>| / ||d_n||` per voxel, ties to the lowest index: planes
/// `table[n, 0..columns], m0, match, valid, energy_kept`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Match {
    pub samples: usize,
    pub atoms: usize,
    pub columns: usize,
    pub h_w: usize,
    /// Atoms of one matrix product.
    pub chunk: usize,
    pub compress: Compress,
}

impl Match {
    pub fn planes(&self) -> usize {
        self.columns + 4
    }
}
