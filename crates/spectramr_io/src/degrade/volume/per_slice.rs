//! The per-slice volume realisations (the owner's `adapters.per_slice` with `Fold.SHARED`): the
//! 2-D axis on `(B, C D, H, W)`, so a subject gets one realisation and a statistic the kernel
//! takes over the coils covers the whole volume. No kernel of its own: host and CUDA run the 2-D
//! stage, with its draws, options, refusals and domain. A `fat_fraction_map` input is the owner's
//! `(B, 1|C, D, H, W)` and is folded with `x`.

use super::super::super::core::error::{Error, Result};
use super::super::inputs::{Input, Values};
use super::super::{Call, Inputs, Source};
use super::geometry::Mode;
use super::{VolumeCall, kspace};

/// Folded in both modes.
const BOTH_MODES: [&str; 5] = [
    "radial_undersamp",
    "nyquist_ghost",
    "t2star_blur",
    "chemical_shift",
    "stimulated_echo",
];

/// Folded for a multislice stack; the 3-D realisation is in [`kspace`] or not ported.
const MULTISLICE: [&str; 13] = [
    "cartesian_undersamp",
    "vd_undersamp",
    "vd_cartesian",
    "gibbs",
    "eddy",
    "partial_fourier",
    "iq_ghost",
    "fov_foldover",
    "tse_t2_blur",
    "t1_shot_blur",
    "cs_recon_artifacts",
    "recon_apodization",
    "zero_fill_interp",
];

/// The inputs that carry a slice axis.
const VOLUME_INPUTS: [&str; 1] = ["fat_fraction_map"];

/// Whether the volume realisation of `name` is this fold.
pub(crate) fn folds(name: &str) -> bool {
    BOTH_MODES.contains(&name) || MULTISLICE.contains(&name)
}

/// Whether `call` runs as this fold: a 3-D call of a [`kspace`] axis has its own kernel.
pub(crate) fn applies(call: &VolumeCall) -> bool {
    folds(call.name) && !(call.geometry.mode == Mode::Volume3d && kspace::AXES.contains(&call.name))
}

/// `call` as the 2-D axis on `(B, C D, H, W)`, with the inputs folded the same way.
pub(crate) fn fold<'a>(call: &VolumeCall<'a>, inputs: &Inputs) -> Result<(Call<'a>, Inputs)> {
    if call.geometry.mode == Mode::Volume3d && MULTISLICE.contains(&call.name) {
        return Err(Error::Value(format!(
            "degradation {:?} has no volume_3d realisation in spectramr_io (ported: \
             multislice_2d); run it on the owner's torch path",
            call.name
        )));
    }
    let [b, c, d, h, w] = call.shape;
    let folded = inputs
        .as_slice()
        .iter()
        .map(|a| fold_input(a, call.shape))
        .collect::<Result<Vec<_>>>()?;
    let two_d = Call {
        source: Source::Registry,
        name: call.name,
        shape: [b, c * d, h, w],
        theta: call.theta,
        master_seed: call.master_seed,
        threads: call.threads,
        pool: None,
        chain: &[],
    };
    Ok((two_d, Inputs::new(folded)?))
}

fn fold_input(a: &Input, [b, c, d, h, w]: [usize; 5]) -> Result<Input> {
    // An undeclared name passes through, so the 2-D stage refuses it by name.
    if !VOLUME_INPUTS.contains(&a.name.as_str()) || matches!(a.values, Values::None) {
        return Ok(a.clone());
    }
    let own = match a.shape[..] {
        [sb, sc, sd, sh, sw] if [sb, sd, sh, sw] == [b, d, h, w] && (sc == 1 || sc == c) => sc,
        _ => {
            return Err(Error::Value(format!(
                "volume kwarg {:?} must be (B, 1|C, D, H, W) = ({b}, 1|{c}, {d}, {h}, {w}), \
                 got {:?}",
                a.name, a.shape
            )));
        }
    };
    let block = d * h * w;
    let values = match &a.values {
        Values::Real(v) => Values::Real(expand(v, (b, c, own), block)),
        Values::Complex(v) => Values::Complex(expand(v, (b, c, own), block)),
        Values::None => Values::None,
    };
    Ok(Input {
        name: a.name.clone(),
        shape: vec![b, c * d, h, w],
        values,
    })
}

/// `[B, own, block]` to `[B, C, block]`, `own` being 1 or `C`.
fn expand<T: Copy>(v: &[T], (b, c, own): (usize, usize, usize), block: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(b * c * block);
    for s in 0..b {
        for k in 0..c {
            out.extend_from_slice(&v[(s * own + k % own) * block..][..block]);
        }
    }
    out
}
