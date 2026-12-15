//! The CUDA launcher of the Subject-level stages (`transforms::device`): a batch dict of device
//! tensors in, the description's named outputs out. torch owns every input, output, the status
//! vector, the workspace and the stream; this enqueues NVRTC kernels on that stream and never
//! synchronises, allocates or copies to the host (host tables go through pinned staging).
//!
//! A single-output stage transform is the degenerate case: its description reads and writes
//! `image`, and the launch is `backend::cuda::transforms::apply` on the `(B, C, X, Y, Z)` view of
//! the image (a 2-D `(B, C, X, Y)` image runs as `Z = 1`). A stage with no CUDA body raises
//! naming it; nothing falls back to the host.

mod acquired;
mod alias;
mod b0;
mod b0_distortion;
mod b1;
mod check;
pub use check::Extents;
mod checks;
mod coil;
pub(super) mod coils;
mod copy;
mod crop_pad;
mod echoes;
mod fft_heads;
pub(crate) mod foreground;
mod graph;
mod homomorphic;
mod hu;
mod joint;
mod kept;
mod kspace_norm;
mod launch;
mod layout;
mod marker;
mod meta_task;
mod mrf;
mod noise_gate;
mod non_cartesian;
mod nufft_recon;
mod operator;
#[cfg(feature = "parity")]
mod piece;
mod pmask;
#[cfg(feature = "parity")]
mod probe;
mod rep;
mod rep_estimate;
mod rep_nex;
mod rep_shift;
#[cfg_attr(not(feature = "parity"), allow(dead_code))]
mod resample;
mod resample_ref;
mod resolution;
mod scale;
mod sfc_keys;
pub(crate) mod sim;
mod sim2rank;
mod single_call;
mod slice_profile;
mod smart;
mod truncation;
mod twin;
mod ulf;
mod undersample;

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::backend::cuda::status;
use crate::backend::cuda::transforms as single;
use crate::core::error::{Error, Result};
use crate::transforms::device::{self, Call, Plan};
use single_call::{checked_bytes, checked_run, single_call, single_plan};

pub(crate) static MODULE: Module = Module {
    name: "subject.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/rng.cu"),
        include_str!("../runtime/cplx.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("../runtime/half.cuh"),
        include_str!("../runtime/interp.cuh"),
        include_str!("acquired.cu"),
        include_str!("rep.cu"),
        include_str!("crop_pad.cu"),
        include_str!("scale.cu"),
        include_str!("layout.cu"),
        include_str!("../runtime/hypot.cu"),
        include_str!("../runtime/hypot64.cu"),
        include_str!("../runtime/powpos.cu"),
        include_str!("coil.cu"),
        include_str!("noise_gate.cu"),
        include_str!("kept.cu"),
        include_str!("truncation.cu"),
        include_str!("copy.cu"),
        include_str!("checks.cu"),
        include_str!("rep_nex.cu"),
        include_str!("rep_shift.cu"),
        include_str!("echoes.cu"),
        include_str!("rep_estimate.cu"),
        include_str!("fft_heads.cu"),
        include_str!("b0.cu"),
        include_str!("marker.cu"),
        include_str!("homomorphic.cu"),
        include_str!("smart.cu"),
        include_str!("graph.cu"),
        include_str!("../runtime/grid_tap.cu"),
        include_str!("joint.cu"),
        include_str!("operator.cu"),
        include_str!("undersample.cu"),
        include_str!("../runtime/select.cu"),
        include_str!("kspace_norm.cu"),
        include_str!("probe.cu"),
        include_str!("../runtime/acos.cu"),
        include_str!("b1.cu"),
        include_str!("pmask.cu"),
        include_str!("sfc_keys.cu")
    ),
    kernels: &[
        "am_scan_f32",
        "am_scan_f64",
        "am_mask",
        "am_status",
        "rp_support",
        "rp_draw",
        "rp_mean",
        "rp_apply",
        "rp_masks",
        "cp_gather1",
        "cp_gather2",
        "cp_gather4",
        "cp_gather8",
        "cp_gather16",
        "cp_gather_x1",
        "cp_gather_x2",
        "cp_gather_x4",
        "cp_gather_x8",
        "cp_gather_x16",
        "fs_scale",
        "hf_d2h",
        "hy_f32",
        "hy_f64",
        "ck_mask_f4",
        "ck_mask_f8",
        "ck_mask_c8",
        "ck_mask_c16",
        "ck_cov_f4",
        "ck_cov_f8",
        "ck_cov_c8",
        "ck_cov_c16",
        "ck_unit_f4",
        "ck_unit_f8",
        "ck_unit_c8",
        "ck_unit_c16",
        "ck_abs16",
        "ck_abs",
        "ck_copy",
        "km_pass",
        "km_window_f4",
        "km_window_f8",
        "km_window_u1",
        "km_window_i2",
        "km_window_u2",
        "km_window_i4",
        "km_window_i8",
        "km_window_c8",
        "km_window_c16",
        "tr_pack_f4",
        "tr_pack_c8",
        "tr_pack_f8",
        "tr_pack_c16",
        "tr_unpack_f4",
        "tr_unpack_c8",
        "tr_unpack_f8",
        "tr_unpack_c16",
        "tr_window_c8",
        "tr_window_c16",
        "us_mask_c8",
        "us_mask_c16",
        "us_mag_c8",
        "us_mag_c16",
        "q_init",
        "q_hist",
        "q_pick",
        "kn_pkeys_f4",
        "kn_pkeys_f8",
        "kn_pkeys_c8",
        "kn_pkeys_c16",
        "kn_ipack_f4",
        "kn_ipack_f8",
        "kn_ipack_c8",
        "kn_rss",
        "kn_level",
        "kn_div_f4",
        "kn_divlog_f4",
        "kn_cmul_f4",
        "kn_div_f8",
        "kn_divlog_f8",
        "kn_cmul_f8",
        "tr_cut1",
        "tr_cut2",
        "tr_cut4",
        "tr_cut8",
        "tr_cut16",
        "tr_matrix",
        "tr_affine",
        "tr_spacing_f4",
        "tr_spacing_f8",
        "tr_spacing_i4",
        "tr_spacing_i8",
        "ng_init",
        "ng_pick",
        "ng_hist_f4",
        "ng_gate_f4",
        "ng_hist_f8",
        "ng_gate_f8",
        "ng_hist_u1",
        "ng_gate_u1",
        "ng_hist_i1",
        "ng_gate_i1",
        "ng_hist_i2",
        "ng_gate_i2",
        "ng_hist_u2",
        "ng_gate_u2",
        "ng_hist_i4",
        "ng_gate_i4",
        "ng_hist_u4",
        "ng_gate_u4",
        "ng_hist_i8",
        "ng_gate_i8",
        "ng_hist_u8",
        "ng_gate_u8",
        "ly_slab1",
        "ly_slab2",
        "ly_slab4",
        "ly_slab8",
        "ly_slab16",
        "ly_c2r",
        "ly_coords",
        "ly_extent",
        "cp_xinit",
        "cp_x1_u1",
        "cp_x2_u1",
        "cp_xf_u1",
        "cp_x1_i1",
        "cp_x2_i1",
        "cp_xf_i1",
        "cp_x1_i2",
        "cp_x2_i2",
        "cp_xf_i2",
        "cp_x1_f2",
        "cp_x2_f2",
        "cp_xf_f2",
        "cp_x1_i4",
        "cp_x2_i4",
        "cp_xf_i4",
        "cp_x1_f4",
        "cp_x2_f4",
        "cp_xf_f4",
        "cp_x1_i8",
        "cp_x2_i8",
        "cp_xf_i8",
        "cp_x1_f8",
        "cp_x2_f8",
        "cp_xf_f8",
        "lf_copy_b1",
        "lf_copy_b2",
        "lf_copy_b4",
        "lf_copy_b8",
        "lf_copy_b16",
        "lf_copy_h_f",
        "lf_copy_h_d",
        "lf_copy_f_d",
        "lf_copy_d_f",
        "lf_copy_f_h",
        "lf_copy_d_h",
        "hd_extent",
        "pr_unit_f",
        "pr_unit_d",
        "pr_res_f",
        "pr_res_d",
        "rn_rot_f",
        "rn_rot_d",
        "rn_comb_f",
        "rn_comb_d",
        "rs_ramp_f",
        "rs_ramp_d",
        "me_echo_f",
        "me_echo_d",
        "rr_cross_f",
        "rr_cross_d",
        "rr_surface",
        "rr_argmax_f",
        "rr_argmax_d",
        "rr_dft",
        "rr_tmp",
        "rr_fine",
        "rr_table",
        "fh_pack_c8",
        "fh_pack_c16",
        "fh_pack_f4",
        "fh_pack_f8",
        "fh_pack_u1",
        "fh_pack_i2",
        "fh_pack_u2",
        "fh_pack_i4",
        "fh_stack_c8",
        "fh_stack_c16",
        "fh_unpack_c8",
        "fh_unpack_c16",
        "fh_window_c8",
        "fh_window_c16",
        "fh_cut1",
        "fh_cut2",
        "fh_cut4",
        "fh_cut8",
        "fh_cut16",
        "b0_map_f",
        "b0_map_d",
        "b0_map_h",
        "fh_mask_c8",
        "fh_mask_c16",
        "fh_mag_c8",
        "fh_mag_c16",
        "mk_peak_f4",
        "mk_peak_f8",
        "mk_peak_c8",
        "mk_peak_c16",
        "mk_plane",
        "mk_out_f",
        "mk_out_d",
        "hb_mag_f4",
        "hb_mag_f8",
        "hb_mag_c8",
        "hb_mag_c16",
        "hb_log",
        "hb_corr",
        "hb_dec_out",
        "hb_peak",
        "hb_fg",
        "hb_ratio",
        "hb_centre",
        "hb_cor_out",
        "sg_gather_1",
        "sg_gather_2",
        "sg_gather_4",
        "sg_gather_8",
        "sg_gather_16",
        "sg_bil_f",
        "sg_bil_d",
        "ge_nodes_0",
        "ge_nodes_1",
        "ge_nodes_2",
        "ge_nodes_3",
        "ge_nodes_4",
        "ge_nodes_5",
        "ge_nodes_6",
        "ge_nodes_7",
        "ge_nodes_8",
        "ge_nodes_9",
        "ge_nodes_10",
        "ge_nodes_11",
        "ge_draw",
        "ge_order",
        "jr_rot_f4",
        "jr_rot_f8",
        "jr_rot_c8",
        "jr_rot_c16",
        "oc_canon_f4f",
        "oc_canon_hf",
        "oc_canon_f4d",
        "oc_canon_f8d",
        "oc_canon_hd",
        "oc_canon_f8f",
        "oc_out_fd",
        "oc_out_dh",
        "oc_maps_c8",
        "oc_mag_c8",
        "oc_maps_c16",
        "oc_mag_c16",
        "oc_den_fc8",
        "oc_sense_fc8",
        "oc_prod_fc8",
        "oc_den_dc8",
        "oc_sense_dc8",
        "oc_prod_dc8",
        "oc_den_dc16",
        "oc_sense_dc16",
        "oc_prod_dc16",
        "oc_shift_f",
        "oc_floor_f",
        "oc_support_f",
        "oc_shift_d",
        "oc_floor_d",
        "oc_support_d",
        "oc_elem_c8",
        "oc_elem_c16",
        "oc_out_ff",
        "oc_out_fh",
        "oc_out_df",
        "oc_out_dd",
        "b1_f4",
        "b1_f8",
        "pm_apply_f4",
        "pm_apply_f8",
        "pm_split_c8",
        "pm_split_c16",
        "sk_jac_f4",
        "sk_jac_f8",
        "sk_status_f4",
        "sk_status_f8",
        "sk_grid_f4",
        "sk_grid_f8",
        "sk_design_f4",
        "sk_design_f8",
    ],
};

use crate::backend::cuda::runtime::common::BLOCK;

/// The caller's device buffers, in the plan's `reads` / `outputs` order.
pub struct Buffers<'a> {
    pub inputs: &'a [u64],
    pub outputs: &'a [u64],
    /// `int32 (B,)` when the plan reports a status, else 0; the item's two `float64` aux slots
    /// follow it (see [`Buffers::aux`]).
    pub status: u64,
    pub workspace: (u64, usize),
    /// The device status record `int32 [5]` with this call's `(op, call)` ids, or 0: one kernel
    /// folds `status` into it after the stage.
    pub record: status::Record,
    /// The binding's tensors' extents; `None` for a stage's internal sub-buffers.
    pub extents: Option<Extents<'a>>,
}

impl Buffers<'_> {
    /// `float64 (B, 2)` aux slots beside the `b` status codes (from byte `8 ceil(b / 2)`, the
    /// caller's one allocation), read on the host only when a code is nonzero; 0 without a status.
    pub fn aux(&self, b: usize) -> u64 {
        status::aux_of(self.status, b)
    }
}

/// A multi-output stage's workspace bytes and launch.
/// What a stage's workspace sizing may read beyond its plan and call. Fields are appended, never
/// reordered, so a new need does not touch every row.
pub struct SizeCtx {
    pub ordinal: i32,
}

type Bytes = fn(&Plan, &Call, &SizeCtx) -> Result<usize>;
type Run = fn(&Dev, &Plan, &Call, &Buffers) -> Result<()>;

/// The multi-output stages with a CUDA body. Lanes append at the end.
const OPS: &[(&str, Bytes, Run)] = &[
    ("AcquiredMeasurement", acquired::bytes, acquired::run),
    ("ComplementaryRepMasking", rep::bytes, rep::run),
    ("ZNormalization", checked_bytes, checked_run),
    ("Crop", crop_pad::bytes, crop_pad::run),
    ("Pad", crop_pad::bytes, crop_pad::run),
    ("CropOrPad", crop_pad::bytes, crop_pad::run),
    ("CentredFit", crop_pad::bytes, crop_pad::run),
    ("FixedScale", scale::bytes, scale::run),
    ("SlabToChannel", layout::bytes, layout::run),
    ("SelectMiddleSlice", layout::bytes, layout::run),
    ("ComplexToRealTransform", layout::bytes, layout::run),
    ("_EnsureMinimumSpatialSize", layout::bytes, layout::run),
    ("CoordinateGridTransform", layout::bytes, layout::run),
    ("CoilSubset", coil::bytes, coil::run),
    ("CoilDropout", coil::bytes, coil::run),
    ("_KSpaceToInputTransform", alias::bytes, alias::run),
    (
        "Sim2RankDegradationTransform",
        sim2rank::bytes,
        sim2rank::run,
    ),
    ("DigitalTwinDegradation", twin::bytes, twin::run),
    ("NoiseGateTransform", noise_gate::bytes, noise_gate::run),
    ("KeptMeasurementCheck", kept::bytes, kept::run),
    ("KSpaceTruncation", truncation::bytes, truncation::run),
    ("ConcatRole", copy::bytes, copy::run),
    ("ContrastViews", copy::bytes, copy::run),
    ("FederatedPair", copy::bytes, copy::run),
    ("RepetitionLayout", copy::bytes, copy::run),
    (
        "RefuseSpatialAugmentationOfPaddedSlice",
        checks::extent_bytes,
        checks::extent_run,
    ),
    (
        "PhaseResidualTransform",
        checks::phase_bytes,
        checks::phase_run,
    ),
    ("RepetitionAverage", rep_nex::bytes, rep_nex::run),
    ("RepetitionTarget", rep_nex::bytes, rep_nex::run),
    ("RepetitionRegister", rep_shift::bytes, rep_shift::run),
    ("BundleMultiEcho", echoes::bytes, echoes::run),
    ("PhysicsSynchronization", fft_heads::bytes, fft_heads::run),
    (
        "ScoutAcquisitionTransform",
        fft_heads::bytes,
        fft_heads::run,
    ),
    ("B0FromEcho", b0::bytes, b0::run),
    ("MetaTaskUndersample", meta_task::bytes, meta_task::run),
    ("SyntheticMarkerTransform", marker::bytes, marker::run),
    (
        "_ResampleToReferenceTransform",
        resample_ref::bytes,
        resample_ref::run,
    ),
    (
        "NonCartesianSimulationTransform",
        non_cartesian::bytes,
        non_cartesian::run,
    ),
    ("MRFSpiralTrajectorySimulation", mrf::bytes, mrf::run),
    (
        "SliceProfileTransform",
        slice_profile::bytes,
        slice_profile::run,
    ),
    ("ResolutionDegradation", resolution::bytes, resolution::run),
    (
        "RandomB0Distortion",
        b0_distortion::bytes,
        b0_distortion::run,
    ),
    ("HardwareUnwarp", hu::bytes, hu::run),
    ("SimulateULFFromQMaps", ulf::bytes, ulf::run),
    ("NufftAdjointRecon", nufft_recon::bytes, nufft_recon::run),
    (
        "AcquiredNoisePower",
        coils::noise_power::bytes,
        coils::noise_power::run,
    ),
    ("CoilWhitening", coils::whiten::bytes, coils::whiten::run),
    (
        "SVDCoilCompressionOnInput",
        coils::compress::bytes,
        coils::compress::run,
    ),
    (
        "CoilCombineTransform",
        coils::combine::bytes,
        coils::combine::run,
    ),
    (
        "ESPIRiTSensitivityTransform",
        coils::espirit::bytes,
        coils::espirit::run,
    ),
    (
        "HomomorphicBiasFieldDecomposition",
        homomorphic::bytes,
        homomorphic::run,
    ),
    (
        "HomomorphicBiasFieldCorrection",
        homomorphic::bytes,
        homomorphic::run,
    ),
    ("SmartGeometricStandardization", smart::bytes, smart::run),
    ("GraphEncodingTransform", graph::bytes, graph::run),
    ("JointKSpaceImageRotation", joint::bytes, joint::run),
    (
        "OperatorConsistentAugmentation",
        operator::bytes,
        operator::run,
    ),
    ("Resample", resample::bytes, resample::run),
    ("Resize", resample::bytes, resample::run),
    (
        "ForegroundMaskExtractor",
        foreground::bytes,
        foreground::run,
    ),
    ("Affine", checked_bytes, checked_run),
    ("RandomAffine", checked_bytes, checked_run),
    ("RescaleIntensity", checked_bytes, checked_run),
    ("DoubleAngleB1", b1::bytes, b1::run),
    ("PhysicsInformedMasking", pmask::bytes, pmask::run),
    (
        "RetrospectiveImageUndersampling",
        undersample::bytes,
        undersample::run,
    ),
    (
        "KSpaceNormalizationTransform",
        kspace_norm::bytes,
        kspace_norm::run,
    ),
    ("SfcConformalFmriKeys", sfc_keys::bytes, sfc_keys::run),
];

/// Every stage name the CUDA backend runs: the multi-output stages, then the single-output
/// stage transforms.
pub fn names() -> Vec<&'static str> {
    let mut v: Vec<&str> = OPS.iter().map(|o| o.0).collect();
    v.extend(
        single::names()
            .into_iter()
            .filter(|n| !v.contains(n))
            .collect::<Vec<_>>(),
    );
    v
}

/// `call`'s plan and workspace bytes on device `ordinal`.
pub fn plan(call: &Call, ordinal: i32) -> Result<(Plan, usize)> {
    if let Some(p) = device::describe(call)? {
        let (_, bytes, _) = lookup(call.name)?;
        let n = bytes(&p, call, &SizeCtx { ordinal })?;
        return Ok((p, n));
    }
    let p = single_plan(call)?;
    let c = single_call(call)?;
    Ok((p, single::workspace(&c.call(), ordinal)?.bytes))
}

#[cfg(feature = "parity")]
pub use piece::{apply_piece, plan_piece};
#[cfg(feature = "parity")]
pub use probe::{PROBES, probe};

/// Run `call` on `ordinal`'s `stream` into the caller's buffers, with the plan and workspace
/// bytes [`plan`] gave for it (planned once per call).
pub fn apply(call: &Call, at: (i32, u64), bufs: &Buffers, planned: (&Plan, usize)) -> Result<()> {
    let body = lookup(call.name).ok().map(|o| o.2);
    launch::launch(call, at, bufs, planned, body)
}

fn lookup(name: &str) -> Result<(&'static str, Bytes, Run)> {
    OPS.iter()
        .find(|o| o.0 == name)
        .copied()
        .ok_or_else(|| unsupported(name))
}

fn unsupported(name: &str) -> Error {
    Error::Unsupported(format!(
        "{name} has no CUDA path; the CUDA backend runs {:?} (a CUDA tensor never falls back \
         to the host)",
        names()
    ))
}

/// The launch context of one multi-output call.
pub(super) struct Dev {
    pub l: Launch,
    pub ws: u64,
    pub ordinal: i32,
}

impl Dev {
    pub fn at(&self, offset: usize) -> u64 {
        self.ws + offset as u64
    }

    pub fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        let blocks = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{n} threads exceed one launch")))?;
        self.l.run(name, (blocks.max(1), 1), BLOCK, args)
    }
}

pub(super) use crate::backend::cuda::runtime::common::{aligned, u};
