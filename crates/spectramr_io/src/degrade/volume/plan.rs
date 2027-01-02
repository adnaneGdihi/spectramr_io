//! What a bound volume op runs, computed once on the host from its options, θ, geometry, draws
//! and inputs: the per-slice tables, the draws and the input fields. The host kernels and the
//! CUDA kernels (`backend::cuda::degrade::volume`) both run a [`VolPlan`], so the checks, the
//! draws and every table have one owner. `None` from [`super::VolRun::plan`] is the identity
//! (θ = 0, after the op's own option checks).

use super::super::super::core::error::Result;
use super::super::{C32, Data, DataMut};
use super::chemistry::{self, ChemPlan};
use super::contrast::{self, ContrastPlan};
use super::cs::{self, Cs3Plan};
use super::field_maps::{self, FieldPlan};
use super::kspace::{self, KspacePlan};
use super::motion::{self, MotionPlan};
use super::noise::{self, ApodPlan, SpikePlan, TonePlan};
use super::receive::{self, ReceivePlan};
use super::sequence::{self, FoldPlan};
use super::{Vol, history, inflow, pve, slice_shift};
use crate::degrade::noise::{ComplexGaussian, Rician};

/// One op's plan.
pub(crate) enum VolPlan {
    /// The input as it is, a real one with its sign (no plan at all gives `|x|`).
    Same,
    /// `through_plane_pve`, multislice: the replicate-padded convolution taps along D.
    Taps(Vec<f32>),
    /// `through_plane_pve`, 3-D: the centred kz window.
    KzWindow(Vec<f32>),
    /// `slice_crosstalk`: one gain per slice.
    SliceGain(Vec<f32>),
    Shift(ShiftPlan),
    History(HistoryPlan),
    Inflow(InflowPlan),
    /// `complex_gaussian`, `rician`: the 2-D kernel on `(B, C, D H, W)`.
    Gaussian {
        snr_max_db: f64,
        snr_min_db: f64,
    },
    Rician {
        sigma_max: f64,
    },
    Tones(TonePlan),
    Apodize(ApodPlan),
    Spike(SpikePlan),
    Receive(ReceivePlan),
    Kspace(KspacePlan),
    Fold(FoldPlan),
    Cs(Cs3Plan),
    Motion(MotionPlan),
    Contrast(ContrastPlan),
    Chemistry(ChemPlan),
    /// `iq_ghost`: the conjugate-mirror gain and the centre DC gain.
    Ghost {
        dc: f32,
        iq: f32,
    },
    Field(FieldPlan),
}

/// `off_resonance_slice_shift`: `shift = -((-ratio f) / bw)` voxels along D from the field `f`.
pub(crate) struct ShiftPlan {
    pub volume: bool,
    pub ratio: f32,
    pub bw: f32,
    pub field: ShiftField,
}

pub(crate) enum ShiftField {
    /// θ times the measured `b0_map_hz`, `[B, D, H, W]`.
    Hz(Vec<f32>),
    /// The seeded smooth field: `k` times the unit-peak field of `modes` (16 uniforms a sample).
    Seeded { k: f32, modes: Vec<f32> },
}

/// `spin_history`: the shot of each `(slice or kz, ky)` line, the per-shot displacement `dz`
/// `[B, S]`, the per-line decay `q^n` `[D, H]`, and the hop gains `[S, 2 max_hop + 1, D]`
/// (multislice) or the inflow excess gain (3-D).
pub(crate) struct HistoryPlan {
    pub multislice: bool,
    pub shots: Vec<usize>,
    pub n_shots: usize,
    pub dz: Vec<f32>,
    pub qn: Vec<f32>,
    pub max_hop: i64,
    pub tables: Vec<f32>,
    pub inflow: f32,
}

/// `inflow_enhancement`: the gain per slice and the vessel weights.
pub(crate) struct InflowPlan {
    pub gain: Vec<f32>,
    pub vessels: Vessels,
}

pub(crate) enum Vessels {
    /// The seeded discs, `[B, H, W]`.
    Discs(Vec<f32>),
    /// The `vessel_map` input clamped to `[0, 1]`, read at the input's index through `strides`
    /// (0 along a broadcast axis).
    Map {
        values: Vec<f32>,
        strides: [usize; 5],
    },
}

impl Vessels {
    /// The weight of element `(b, c, k, j, i)` of the `[B, C, D, H, W]` input.
    pub(crate) fn at(&self, at: [usize; 5], [_, _, _, h, w]: [usize; 5]) -> f32 {
        match self {
            Vessels::Discs(d) => d[(at[0] * h + at[3]) * w + at[4]],
            Vessels::Map { values, strides } => {
                values[at.iter().zip(strides).map(|(p, s)| p * s).sum::<usize>()]
            }
        }
    }
}

impl VolPlan {
    /// Whether the op runs on a real input as it is, so its sign is kept.
    pub(crate) fn keeps_real(&self) -> bool {
        match self {
            VolPlan::Same | VolPlan::Fold(_) => true,
            VolPlan::Contrast(p) => p.keeps_real(),
            VolPlan::Chemistry(p) => p.keeps_real(),
            _ => false,
        }
    }
}

/// A plan that [`keeps_real`](VolPlan::keeps_real) on a real input.
pub(crate) fn run_real(plan: &VolPlan, v: &Vol, x: &[f32], out: &mut [f32]) -> Result<()> {
    match plan {
        VolPlan::Chemistry(p) => chemistry::run_image(p, v, x, out),
        VolPlan::Contrast(p) => contrast::run_host(p, v, Data::Real(x), DataMut::Real(out)),
        VolPlan::Same => {
            out.copy_from_slice(x);
            Ok(())
        }
        &VolPlan::Fold(p) => {
            out.copy_from_slice(x);
            sequence::run_fold(p, v, DataMut::Real(out))
        }
        _ => unreachable!("the other plans run on the lifted input"),
    }
}

/// `plan` on the host: the identity for `None`.
pub(crate) fn run_host(plan: Option<&VolPlan>, v: &Vol, x: &[C32], out: &mut [C32]) -> Result<()> {
    match plan {
        None | Some(VolPlan::Same) => {
            out.copy_from_slice(x);
            Ok(())
        }
        Some(VolPlan::Taps(t)) => {
            pve::run_taps(t, v, x, out);
            Ok(())
        }
        Some(VolPlan::KzWindow(win)) => pve::run_window(win, v, x, out),
        Some(VolPlan::SliceGain(g)) => {
            let [b, c, d, h, w] = v.shape;
            let plane = h * w;
            for bc in 0..b * c {
                for (k, &g) in g.iter().enumerate().take(d) {
                    let r = (bc * d + k) * plane..(bc * d + k + 1) * plane;
                    for (o, z) in out[r.clone()].iter_mut().zip(&x[r]) {
                        *o = *z * g;
                    }
                }
            }
            Ok(())
        }
        Some(VolPlan::Shift(p)) => slice_shift::run_host(p, v, x, out),
        Some(VolPlan::History(p)) => history::run_host(p, v, x, out),
        Some(VolPlan::Inflow(p)) => {
            inflow::run_host(p, v, x, out);
            Ok(())
        }
        Some(&VolPlan::Gaussian {
            snr_max_db,
            snr_min_db,
        }) => {
            let o = ComplexGaussian {
                snr_max_db,
                snr_min_db,
            };
            noise::run_gaussian(&o, v, x, out)
        }
        Some(&VolPlan::Rician { sigma_max }) => noise::run_rician(&Rician { sigma_max }, v, x, out),
        Some(VolPlan::Tones(p)) => noise::run_tones(p, v, x, out),
        Some(VolPlan::Apodize(p)) => noise::run_apodize(p, v, x, out),
        Some(VolPlan::Spike(p)) => noise::run_spike(p, v, x, out),
        Some(VolPlan::Receive(p)) => receive::run_host(p, v, x, out),
        Some(VolPlan::Kspace(p)) => kspace::run_host(p, v, x, out),
        Some(&VolPlan::Fold(p)) => {
            out.copy_from_slice(x);
            sequence::run_fold(p, v, DataMut::Complex(out))
        }
        Some(VolPlan::Cs(p)) => cs::run_host(p, v, x, out),
        Some(VolPlan::Motion(p)) => motion::run_host(p, v, x, out),
        Some(VolPlan::Contrast(p)) => {
            contrast::run_host(p, v, Data::Complex(x), DataMut::Complex(out))
        }
        Some(VolPlan::Chemistry(p)) => chemistry::run_host(p, v, x, out),
        Some(&VolPlan::Ghost { dc, iq }) => kspace::run_ghost((dc, iq), v, x, out),
        Some(VolPlan::Field(p)) => field_maps::run_host(p, v, x, out),
    }
}
