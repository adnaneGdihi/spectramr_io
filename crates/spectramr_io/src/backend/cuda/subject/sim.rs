//! The NVRTC module of the simulation stages (L9g: Sim2Rank, the twin, the NUFFT stages, slice
//! profile, resolution, B0, ULF, unwarp), apart from the Subject module so its kernels grow
//! without touching the shared table.

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

pub(crate) static MODULE: Module = Module {
    name: "sim.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/hypot64.cu"),
        include_str!("../runtime/powpos_tab.cuh"),
        include_str!("../runtime/powpos.cu"),
        include_str!("../runtime/interp.cuh"),
        include_str!("sim.cu"),
        include_str!("sim_filter.cu"),
        include_str!("sim_warp.cu"),
        include_str!("../runtime/ernst.cuh"),
        include_str!("sim_ulf.cu"),
        include_str!("../runtime/nufft_taps.cuh"),
        include_str!("sim_nufft.cu"),
        include_str!("../runtime/select.cu")
    ),
    kernels: &[
        "s2_canon4",
        "s2_canon8",
        "s2_negative",
        "s2_fold",
        "tw_join",
        "tw_split",
        "tw_cut",
        "tw_place",
        "nc_lift_f4",
        "nc_lift_f8",
        "nc_lift_c8",
        "nc_lift_c16",
        "nc_mag",
        "nc_noise",
        "nc_bcast",
        "mr_mag",
        "sp_corr_f4",
        "sp_corr_f8",
        "rs_lift_f4",
        "rs_lift_f8",
        "rs_lift_c8",
        "rs_lift_c16",
        "rs_mask_c8",
        "rs_mask_c16",
        "rs_out_f4",
        "rs_out_f8",
        "rs_out_c8",
        "rs_out_c16",
        "b0_warp_f4",
        "b0_warp_c8",
        "hu_field_f4",
        "hu_field_f8",
        "hu_pull_f4",
        "hu_pull_c8",
        "hu_pull_f8",
        "hu_pull_c16",
        "ulf_mxy_f4",
        "ulf_mxy_f8",
        "ulf_add",
        "ulf_out",
        "ulf_keys_f4",
        "ulf_keys_f8",
        "ulf_units",
        "ulf_eye",
        "q_init_count",
        "q_hist",
        "q_pick",
        "nr_gather",
        "nr_coords",
        "nr_ramp",
        "nr_pm_taps",
        "nr_pm_spread",
        "nr_pm_gather",
    ],
};

const BLOCK: u32 = 256;

/// The simulation kernels on `ordinal`, launched on `stream`.
pub(super) struct Sim(pub Launch);

impl Sim {
    pub fn new(ordinal: i32, stream: u64) -> Result<Self> {
        Ok(Sim(Launch::new(&MODULE, ordinal, stream)?))
    }

    /// `name` over `n` threads in blocks of 256.
    pub fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        let blocks = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{n} threads exceed one launch")))?;
        self.0.run(name, (blocks.max(1), 1), BLOCK, args)
    }
}
