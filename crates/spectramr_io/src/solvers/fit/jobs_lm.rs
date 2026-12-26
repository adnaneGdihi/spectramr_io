//! The job of the Levenberg-Marquardt engine, part of [`super::jobs`].

/// Largest number of parameters of an [`Lm`] model.
pub const MAX_LM: usize = 8;

/// Largest number of aliases an [`Lm`] model is refitted from.
pub const MAX_ALIAS: usize = 6;

/// Values of `d_star` the start of an IVIM fit is searched on.
pub const IVIM_GRID: usize = 48;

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
    /// b-value splitting the initialiser, the bounds of `d_star`, `b` and [`IVIM_GRID`] rows of
    /// `exp(-b d_star)` over a logarithmic grid of `d_star`.
    Ivim = 2,
    /// Extended Tofts, `theta = (ktrans 1/s, ve, vp)`, on a uniform time axis. Constants `dt, Cp`.
    Tofts = 3,
    /// The same without `vp`.
    ToftsNoVp = 4,
    /// `peak (u e^{1 - u})^alpha`, `u = (t - t0) / (alpha beta)`, 0 up to `t0`,
    /// `theta = (peak, t0, alpha, beta)`. Constants: [`gamma_atoms`], `t`, then that many rows
    /// of `t0, alpha, beta, norm` and the unit curve.
    Gamma = 5,
    /// Single-bolus kinetic model of ASL, `theta = (f 1/s, delta s)`; `aux` is M0. Constants:
    /// `[pasl, tau, t1_blood, t1_tissue, 2 alpha / lambda, delta_max]`, the delays.
    Buxton = 6,
    /// One Lorentzian line of a Z-spectrum. Constants as [`LmModel::CestLorentzians`].
    Wassr = 7,
    /// Water, amide and NOE Lorentzian lines. Constants: `centres[3], n0, n`, the reference
    /// indices, the spectrum indices and offsets (ascending).
    CestLorentzians = 8,
}

impl LmModel {
    /// Maps before `residual, valid, reason, iterations`; as many variances may follow them.
    pub fn maps(self) -> usize {
        match self {
            LmModel::Buxton => 2,
            LmModel::Vfa | LmModel::Wassr => 3,
            LmModel::CestLorentzians => 7,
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
                LmModel::Ivim => 3 + self.e * (1 + IVIM_GRID),
                LmModel::Buxton => 6 + self.e,
                LmModel::Wassr | LmModel::CestLorentzians => 5 + 3 * self.e,
                LmModel::Gamma => 1 + self.e + gamma_atoms(self.e) * (4 + self.e),
            }
    }
}
