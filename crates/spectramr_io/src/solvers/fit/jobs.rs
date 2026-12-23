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
    /// `c_0 .. c_{P-1}, residual, valid` of `ln |y|`; a floored sample sets `valid` 0.
    LogCoefficients = 3,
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
            Rule::Coefficients | Rule::LogCoefficients => self.p + 2,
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

/// Largest number of parameters of an [`Lm`] model.
pub const MAX_LM: usize = 4;

/// Largest number of aliases an [`Lm`] model is refitted from.
pub const MAX_ALIAS: usize = 6;

/// The models of [`Lm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum LmModel {
    /// `c exp((-r2 + i 2 pi f) t)` of complex echoes, `theta = (Re c, Im c, r2 1/ms, f cycles/ms)`.
    /// Constants: `t` in ms, the period of `f` (0 none), the number of aliases and their shifts.
    R2StarB0 = 0,
    /// The spoiled gradient echo of flip angles `a`, `theta = (A, r1 1/ms)` with `A = m0 (1 - E1)`,
    /// which stays smooth through `r1 = 0`. Constants `TR, a`; `aux` is the transmit ratio.
    Vfa = 1,
    /// `s0 (f exp(-b d_star) + (1 - f) exp(-b d))`, `theta = (s0, f, d, d_star)`. Constants: the
    /// b-value splitting the initialiser, the bounds of `d_star`, `b`.
    Ivim = 2,
    /// Extended Tofts, `theta = (ktrans 1/s, ve, vp)`, on a uniform time axis. Constants `dt, Cp`.
    Tofts = 3,
    /// The same without `vp`.
    ToftsNoVp = 4,
    /// `peak (u e^{1 - u})^alpha`, `u = (t - t0) / (alpha beta)`, 0 up to `t0`,
    /// `theta = (peak, t0, alpha, beta)`. Constants `t`, then [`gamma_atoms`] rows of `t0,
    /// alpha, beta, norm` and the unit curve.
    Gamma = 5,
}

impl LmModel {
    /// Maps before `residual, valid, reason, iterations`; as many variances may follow them.
    pub fn maps(self) -> usize {
        match self {
            LmModel::Vfa => 3,
            _ => 4,
        }
    }
}

/// The shapes of the curves a gamma variate is started from: `alpha`, and the number of `beta`
/// from half a frame to a sixth of the series. Arrival times go in half frames.
pub const GAMMA_ALPHA: [f64; 6] = [1.0, 1.5, 2.5, 4.0, 6.0, 9.0];
pub const GAMMA_BETAS: usize = 7;
/// Starts a gamma variate is refined from.
pub const GAMMA_STARTS: usize = 1 + MAX_ALIAS;

/// Curves in the start table of `e` frames.
pub fn gamma_atoms(e: usize) -> usize {
    2 * e * GAMMA_ALPHA.len() * GAMMA_BETAS
}

/// Why a voxel of [`Lm`] is not valid; 0 where it is. `MaxIter` is the largest on purpose: its
/// peak over an item gives the item's status.
pub mod reason {
    /// A sample is zero or floored.
    pub const NO_SIGNAL: f64 = 1.0;
    /// A parameter sits on a bound.
    pub const BOUND: f64 = 2.0;
    /// The model does not explain the samples, or does not determine its parameters.
    pub const POOR_FIT: f64 = 3.0;
    /// Two aliases of the frequency fit equally well within the noise.
    pub const ALIAS: f64 = 4.0;
    pub const MAX_ITER: f64 = 5.0;
}

/// Bounded Levenberg-Marquardt per voxel with Nielsen damping and Marquardt scaling, from the
/// model's own initialiser; `max_iter` 0 keeps the initialiser. Planes: the model's maps,
/// `residual, valid, reason, iterations` and, with `variance`, the variances of the maps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lm {
    pub model: LmModel,
    /// Samples along the coupled axis.
    pub e: usize,
    pub h_w: usize,
    pub max_iter: u32,
    pub gtol: f64,
    pub xtol: f64,
    /// Valid only if `||r||^2 <= limit ||z||^2`.
    pub limit: f64,
    /// A sample at most this times the voxel's peak is floored.
    pub floor: f64,
    pub variance: bool,
}

impl Lm {
    pub fn planes(&self) -> usize {
        self.model.maps() * (1 + usize::from(self.variance)) + 4
    }

    /// `lower[MAX_LM], upper[MAX_LM]`, the model's constants.
    pub fn table_len(&self) -> usize {
        2 * MAX_LM
            + match self.model {
                LmModel::R2StarB0 => self.e + 2 + MAX_ALIAS,
                LmModel::Vfa | LmModel::Tofts | LmModel::ToftsNoVp => 1 + self.e,
                LmModel::Ivim => 3 + self.e,
                LmModel::Gamma => self.e + gamma_atoms(self.e) * (4 + self.e),
            }
    }
}

/// The symmetric `3 x 3` tensor of the log-linear coefficients `ln s0, Dxx, Dyy, Dzz, Dxy, Dxz,
/// Dyz, residual, valid`: planes `md, fa, ad, rd, eigenvalues[3] (descending), direction[3],
/// tensor[6], s0, residual, valid`. A negative eigenvalue sets `valid` 0, and then every map is NaN.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tensor {
    pub h_w: usize,
    /// A tensor whose squared size is at most this is no diffusion: its `fa` is 0.
    pub floor: f64,
}

impl Tensor {
    /// Planes of the input.
    pub const FROM: usize = 9;
    /// Planes of the output.
    pub const PLANES: usize = 19;
}

/// Largest number of samples of a [`Dsc`].
pub const MAX_DSC: usize = 256;

/// The residue function `r = P c` of concentration curves and its summaries: planes
/// `cbf (1/s), cbv, mtt s, tmax s, valid`. The table is `P (lags, E)`, then the AIF.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dsc {
    pub e: usize,
    /// Rows of `P`: `e`, or `2 e` with a block-circulant system, whose upper half are lags < 0.
    pub lags: usize,
    pub h_w: usize,
    pub dt: f64,
    /// Valid only if the bolus peak stands this many noise deviations above the median; 0 is off.
    pub min_snr: f64,
}

impl Dsc {
    pub const PLANES: usize = 5;

    pub fn table_len(&self) -> usize {
        (self.lags + 1) * self.e
    }
}

/// Largest number of resonances and of samples of an [`Amares`] fit.
pub const MAX_LINES: usize = 8;
pub const MAX_FID: usize = 4096;

/// `k` damped oscillators fitted to `e` complex samples, without the first `skip`, by
/// Levenberg-Marquardt over `q` free parameters. Planes: amplitude, frequency, linewidth and phase
/// of each line, their variances `(k, 4)`, `residual, valid, reason, iterations`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Amares {
    pub e: usize,
    pub skip: usize,
    pub k: usize,
    pub q: usize,
    pub h_w: usize,
    /// Dwell time, s.
    pub dt: f64,
    pub max_iter: u32,
    pub gtol: f64,
    pub xtol: f64,
    /// Valid only if `||r||^2 <= limit ||z||^2`.
    pub limit: f64,
}

impl Amares {
    pub fn planes(&self) -> usize {
        8 * self.k + 4
    }

    /// Per line and quantity the slot, ratio and offset; per slot the bounds and the start.
    pub fn table_len(&self) -> usize {
        12 * self.k + 12 * MAX_LINES
    }
}
