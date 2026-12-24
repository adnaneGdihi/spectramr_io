//! The CUDA bodies of the coil stages (`transforms::device::{noise_power, whiten, compress,
//! combine, espirit}`): one NVRTC module of their own (`coils.cu`), launched on the caller's
//! stream inside the Subject launcher's context. The dense linear algebra (`la.cu`, `eigh.cu`,
//! `eigh_top.cu`, `eigh_blk.cu`) ports `kernels::linalg` statement for statement in float64, so
//! a device item gives the host's bits.

pub(super) mod combine;
pub(super) mod compress;
pub(super) mod espirit;
pub(super) mod head;
pub(super) mod head_pr;
pub(super) mod noise_power;
pub(in crate::backend::cuda) mod sense;
pub(super) mod whiten;

use super::Dev;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

macro_rules! coils_module {
    ($pre:literal) => {
        Module {
            name: "coils.cu",
            source: concat!(
                $pre,
                include_str!("../../runtime/fconst.cuh"),
                include_str!("../../runtime/hypot.cu"),
                include_str!("../../runtime/hypot64.cu"),
                include_str!("../../runtime/cplx.cuh"),
                include_str!("../../runtime/half.cuh"),
                include_str!("../../runtime/reduce.cuh"),
                include_str!("la.cu"),
                include_str!("eigh.cu"),
                include_str!("eigh_top.cu"),
                include_str!("eigh_blk.cu"),
                include_str!("noise_power.cu"),
                include_str!("whiten.cu"),
                include_str!("compress.cu"),
                include_str!("combine.cu"),
                include_str!("espirit_inv.cu"),
                include_str!("espirit_td.cu"),
                include_str!("espirit.cu"),
                include_str!("espirit_back.cu"),
                include_str!("head.cu"),
                include_str!("phase_ref.cu"),
            ),
            kernels: &[
                "np_count_c8",
                "np_count_c16",
                "np_zero",
                "np_finish",
                "wh_zca",
                "wh_mix_f4",
                "wh_mix_f8",
                "wh_eye",
                "wh_unit_f4",
                "wh_unit_f8",
                "wh_unit_c8",
                "wh_unit_c16",
                "wh_abs_c8",
                "wh_abs_c16",
                "cc_leaf_f4",
                "cc_leaf_f8",
                "cc_gram",
                "cc_basis",
                "cc_mix_f4",
                "cc_mix_f8",
                "cb_gather",
                "cb_combine",
                "cb_sense_floor",
                "cb_rss_image",
                "cb_scatter",
                "ec_leaf",
                "ec_td_load",
                "ec_td_house",
                "ec_td_matvec",
                "ec_td_up",
                "ec_td_update",
                "ec_calib",
                "ec_back",
                "ec_proj",
                "ec_corr",
                "ec_rows",
                "ec_pixel",
                "ec_fraction",
                "hd_load_f4",
                "hd_shift_f4",
                "hd_rss_f4",
                "hd_mag_f4",
                "hd_join_f4",
                "hd_div_f4",
                "hd_emit_f4_f4",
                "hd_emit_f4_f8",
                "hd_load_f8",
                "hd_shift_f8",
                "hd_rss_f8",
                "hd_mag_f8",
                "hd_join_f8",
                "hd_div_f8",
                "hd_emit_f8_f4",
                "hd_emit_f8_f8",
                "hd_emit_f4_h2",
                "hd_emit_f8_h2",
                "pr_refs",
                "pr_eye",
                "pr_energy_f4",
                "pr_combine_f4",
                "pr_emit_f4_f4",
                "pr_emit_f4_f8",
                "pr_support_f4",
                "pr_energy_f8",
                "pr_combine_f8",
                "pr_emit_f8_f4",
                "pr_emit_f8_f8",
                "pr_emit_f4_h2",
                "pr_emit_f8_h2",
                "pr_support_f8",
            ],
        }
    };
}

#[cfg(not(feature = "ec-profile"))]
pub(in crate::backend::cuda) static MODULE: Module = coils_module!("");
/// The `ec-profile` diagnostic build: ESPIRiT's calibration times its phases (espirit.rs).
#[cfg(feature = "ec-profile")]
pub(in crate::backend::cuda) static MODULE: Module = coils_module!("#define EC_PROFILE\n");

/// This module's launch context on the call's device and stream.
pub(super) struct Coils {
    pub l: Launch,
}

impl Coils {
    pub fn new(dev: &Dev) -> Result<Self> {
        Ok(Self {
            l: Launch::new(&MODULE, dev.ordinal, dev.l.stream())?,
        })
    }

    /// `n` threads in blocks of `block` over a 1-D grid.
    pub fn run(&self, name: &str, n: usize, block: u32, args: &mut [Arg]) -> Result<()> {
        let blocks = u32::try_from(n.div_ceil(block as usize))
            .map_err(|_| Error::Unsupported(format!("{name}: {n} threads exceed one launch")))?;
        self.l.run(name, (blocks.max(1), 1), block, args)
    }
}

pub(super) use crate::backend::cuda::runtime::common::u;
