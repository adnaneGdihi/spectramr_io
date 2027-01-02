//! The physics-field degradations on the device (lane L9a): per-sample field maps synthesised on
//! the device from the host's draws and options, per-sample reductions (peak, extrema, support
//! means) by exact atomics or fixed-order partials, and one pass that multiplies or gathers `x`.
//! The op description (options, draws, scalars, the host's own plan functions) stays in the host
//! op's module; this module only enqueues kernels from its own NVRTC module on the call's stream.
//!
//! Unlike the shared table's ops, these run in the host op's own domain: a float32 input is not
//! lifted first, so a core op keeps its sign and a gather op returns `|y|` (`Io::real`).

mod b0;
mod chem;
pub(super) mod contrast;
pub(super) mod fields;
mod flow;
mod geo;
mod magic;
pub(super) mod maps;
mod metal;
pub(super) mod prep;
mod ramps;
pub(super) mod regions;
mod rician;
mod slab;
mod sus;
pub(super) mod transmit;

use super::{BLOCK, Dev, Outcome};
use crate::backend::cuda::runtime::common::grid_checked;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::Ctx;

pub(crate) static PHYS: Module = Module {
    name: "degrade_phys.cu",
    source: concat!(
        include_str!("../../runtime/rng.cu"),
        include_str!("../../runtime/fconst.cuh"),
        include_str!("../../runtime/hypot.cu"),
        include_str!("../../runtime/sincos.cu"),
        include_str!("../../runtime/smfield.cu"),
        include_str!("../../runtime/powpos.cu"),
        include_str!("../../runtime/warp.cu"),
        include_str!("../../runtime/cplx.cuh"),
        include_str!("../../runtime/interp.cuh"),
        include_str!("field.cu"),
        include_str!("maps.cu"),
        include_str!("metal.cu"),
        include_str!("magic.cu"),
        include_str!("../../runtime/ernst.cuh"),
        include_str!("contrast.cu"),
        include_str!("prep.cu"),
        include_str!("rician.cu"),
        include_str!("b0.cu"),
        include_str!("sus.cu"),
        include_str!("geo.cu"),
        include_str!("chem.cu"),
        include_str!("flow.cu"),
        include_str!("slab.cu"),
    ),
    kernels: &[
        "ph_sm_tab",
        "ph_sm_field",
        "ph_div_peak",
        "ph_minmax",
        "ph_mul",
        "ph_supmag",
        "ph_sup_sums",
        "ph_sup_mean",
        "ph_ratio",
        "ph_miscal_tab",
        "ph_affine",
        "ph_csp_gain",
        "ph_b1_shape",
        "ph_dielectric",
        "mt_map",
        "mt_lists",
        "mt_gather",
        "mg_bits",
        "mg_fill",
        "mg_scan",
        "mg_patch",
        "mg_mod",
        "fc_mxy",
        "fc_ratio",
        "fc_peak",
        "fc_sums",
        "fc_scale",
        "fc_apply",
        "pr_inversion",
        "pr_abs_keys",
        "pr_fat_sat",
        "rc_keys",
        "rc_level",
        "rc_apply",
        "b0_grad",
        "b0_apply",
        "ph_fabs",
        "cc_apply",
        "bs_field",
        "bs_b1",
        "sc_chi",
        "sc_peak",
        "sc_apply",
        "bg_poly",
        "bg_center",
        "bg_apply",
        "bg_field",
        "gw_disp",
        "gw_apply",
        "gn_apply",
        "ch_split",
        "ch_col",
        "ch_add",
        "fl_split",
        "fl_line",
        "fl_add",
        "fl_gain",
        "gr_apply",
    ],
};

/// Partials per sample of `ph_sup_sums` (its `PRB`).
pub(super) const PRB: usize = 256;

pub(super) type Opts<'a> = &'a [(String, Meta)];

/// The call's input and output, in the input's dtype.
#[derive(Clone, Copy)]
pub(super) struct Io {
    pub x: u64,
    pub out: u64,
    pub real: bool,
}

/// A native-domain device body.
pub(super) type Run = fn(&Dev, &Ctx, Opts, Io) -> Result<Outcome>;
pub(super) use super::Extra;

/// The physics-field ops this module runs (appended as one block, so lanes rebase cleanly).
pub(super) use ramps::LIFTED;

pub(super) const OPS: &[(&str, Run, Extra)] = &[
    ("coil_miscal", maps::coil_miscal, maps::plain_extra),
    (
        "chemical_shift_phase",
        maps::chemical_shift_phase,
        maps::plain_extra,
    ),
    ("b1_transmit", transmit::b1_transmit, maps::coil_extra),
    ("dielectric_b1", transmit::dielectric_b1, maps::plain_extra),
    ("metal_artifact", metal::run, metal::extra),
    ("magic_angle", magic::run, magic::extra),
    ("field_contrast", contrast::run, contrast::extra),
    (
        "imperfect_inversion",
        prep::inversion,
        prep::inversion_extra,
    ),
    ("imperfect_fat_sat", prep::fat_sat, prep::fat_sat_extra),
    ("rician", rician::run, rician::extra),
    ("b0", b0::run, b0::extra),
    ("concomitant_phase", b0::concomitant, b0::extra),
    ("bias", b0::bias, b0::bias_extra),
    ("susceptibility", sus::run, sus::extra),
    ("b0_geometric_distortion", geo::run, geo::extra),
    ("geometric_warp", geo::warp, geo::warp_extra),
    ("gradient_nonlinearity", geo::gnl, geo::gnl_extra),
    ("flow_voids", flow::voids, flow::extra),
    ("gradwarp_residual", slab::residual, slab::extra),
];

/// This module's launch context on the call's device and stream.
pub(super) struct Ph<'a> {
    pub dev: &'a Dev,
    pub l: Launch,
}

impl<'a> Ph<'a> {
    pub fn new(dev: &'a Dev) -> Result<Self> {
        Ok(Ph {
            dev,
            l: Launch::new(&PHYS, dev.ordinal, dev.l.stream())?,
        })
    }

    /// `n` threads in blocks of [`BLOCK`].
    pub fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        self.l.run(name, grid_checked(n)?, BLOCK, args)
    }

    /// A pointer `off` bytes into the op's extra region.
    pub fn at(&self, off: usize) -> u64 {
        self.dev.at(self.dev.lay.extra + off)
    }

    /// `out = x f` in the input's domain: `per` consecutive `(sample, coil)` planes share a plane
    /// of `f`; `absval` returns a real input's `|x f|` (a gather op's lifted magnitude).
    pub fn mul(&self, io: Io, f: u64, per: usize, absval: bool) -> Result<()> {
        let [_, _, h, w] = self.dev.shape;
        let n = self.dev.elems();
        let mut a = [
            Arg::P(io.x),
            Arg::P(io.out),
            Arg::P(f),
            Arg::L((h * w) as u64),
            u(per),
            Arg::L(n as u64),
            Arg::U(io.real.into()),
            Arg::U(absval.into()),
        ];
        self.run("ph_mul", n, &mut a)
    }
}

pub(super) use crate::backend::cuda::runtime::common::u;
