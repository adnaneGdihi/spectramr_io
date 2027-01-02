//! Backend-neutral descriptions of Subject-level stages on whole batches: which keys of a batch
//! dict a stage reads, the outputs it writes (key, shape, dtype), the host tables it needs and
//! whether it reports per-item data checks. A backend (`backend::cuda::subject`) launches a
//! description; a description names no runtime, stream or library, so another backend can launch
//! the same plan.
//!
//! The batch contract: an image entry is the host items stacked, `(B, C, X, Y, Z)`, or
//! `(B, C, X, Y)` for a 2-D image (`Z = 1` squeezed); every image-shaped output keeps the rank of
//! the image it derives from, and a 0-d per-item entry is `(B,)`. Outputs equal the host stage's
//! for the same item and draws, key for key, shape for shape, dtype for dtype.
//!
//! A single-output transform is the degenerate case ([`single`]): it reads `image` and writes it
//! back with the same shape and dtype.

pub mod acquired;
pub mod affine_check;
pub mod b0;
pub mod b0_distortion;
pub mod centred_fit;
pub mod checks;
pub mod coil_head;
mod coil_head_axes;
mod coil_head_meta;
pub mod coil_head_pr;
pub mod coil_keep;
pub mod combine;
pub mod compress;
pub mod concat;
pub mod copies;
pub mod crop_pad;
pub mod degrade;
pub mod digital_twin;
pub mod double_angle;
pub mod echoes;
mod eigh_status;
pub mod espirit;
pub mod fft_heads;
pub mod fixed_scale;
pub mod foreground;
pub mod graph;
pub mod hardware_unwarp;
pub mod heads;
pub mod heads_rep;
pub mod homomorphic;
pub mod image_norm;
pub mod joint;
pub mod kept;
pub mod kspace_input;
pub mod kspace_norm;
mod kspace_norm_job;
pub mod layout;
pub mod marker;
pub mod masked;
pub mod meta_task;
pub mod mrf_spiral;
pub mod noise_gate;
pub mod noise_power;
pub mod non_cartesian;
pub mod nufft_recon;
pub mod operator;
pub mod physics_mask;
pub mod plan_cache;
pub mod prepared;
pub mod qmap_ulf;
pub mod rep;
pub mod rep_nex;
pub mod rep_shift;
pub mod rep_window;
pub mod resample;
pub mod resample_ref;
pub mod rescale_mask;
pub mod resize;
pub mod resolution;
pub mod select_check;
pub mod sfc_keys;
pub mod sim2rank;
pub mod slice_profile;
pub mod smart;
pub mod space;
pub mod truncation;
pub mod undersample;
pub mod whiten;
pub mod znorm;

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::sample::args::Args;
use super::super::sample::args::Res;
use super::project::digital_twin::EXTENT;
use super::project::lesion::LESION_INPUTS;
use super::stage::{SELECT_OPTIONS, StageSpec};

/// A tensor of the batch: its shape and dtype.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorDesc {
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// One output the caller allocates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Output {
    pub key: String,
    pub shape: Vec<usize>,
    pub dtype: DType,
}

/// One call: the stage, the batch's tensors, each item's options and non-tensor entries
/// (`file_id`, `slice_index`) and the items' stream keys.
pub struct Call<'a> {
    pub name: &'a str,
    pub inputs: &'a [(String, TensorDesc)],
    pub items: &'a [Vec<(String, Meta)>],
    pub meta: &'a [Vec<(String, Meta)>],
    pub seeds: Option<&'a [u64]>,
    pub image: &'a str,
    /// Each item's resources beside its options (core handles); empty when the stage takes none.
    pub res: &'a [Vec<(String, Res)>],
    /// Host values a body converts once for its sizing and its launch.
    pub prepared: prepared::Prepared,
}

/// What a backend launches.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// The input keys, in the order the backend receives their addresses.
    pub reads: Vec<String>,
    /// The outputs, in the order the backend receives their addresses.
    pub outputs: Vec<Output>,
    /// Host tables the backend uploads, as bytes.
    pub tables: Vec<u8>,
    /// Whether the stage writes one `int32` status per item (0: the host would have passed).
    pub status: bool,
    /// The op's launch parameters (backend-neutral numbers: sizes, flags, fractions).
    pub params: Vec<f64>,
    /// Non-tensor entries the stage adds, one value per item: they stay host-side on the
    /// device batch as the B-long list the host collate gives (`file_id`'s form).
    pub host: Vec<(String, Vec<Meta>)>,
    /// Entries the stage consumes (private stamps and stacks the host stage removes): the device
    /// batch drops them, so its keys are the host-collated batch's.
    pub drops: Vec<String>,
    /// New images, as `(output, source, kind)`: on a batch of the collate's image dicts the
    /// output comes back as the source's dict with this data, `type` = `kind` (`"intensity"`,
    /// `"label"`, or `""` to keep the source's) and, unless the stage writes
    /// `"<output>.affine"`, the source's affine.
    pub like: Vec<(String, String, String)>,
    /// `RuntimeWarning` messages the host stage would raise for this call, one per time the host
    /// raises it (per item when it warns per item), built by the host stage's own message fn.
    pub warnings: Vec<String>,
}

/// One [`Plan::like`] row.
pub fn like(out: &str, source: &str, kind: &str) -> (String, String, String) {
    (out.into(), source.into(), kind.into())
}

type Describe = fn(&Call) -> Result<Plan>;

/// One `SUBJECT` row of a description module.
macro_rules! row {
    ($name:literal, $m:ident) => {
        ($name, $m::describe, $m::REASONS, $m::message)
    };
}
/// What a status message may read besides its code: the failing item's two aux slots (written
/// by the kernel beside the code), its `file_id`, its options and the call's image key.
pub struct MsgCtx<'a> {
    pub aux: [f64; 2],
    pub file_id: &'a str,
    pub item: &'a [(String, Meta)],
    pub image: &'a str,
}

/// The host's text for a status code of one item.
type Message = fn(i32, &MsgCtx) -> String;
/// Status codes `lo..=hi` and the reason each range stands for (0: the host would have passed).
/// A positive code is an error the host raises; a negative one, a warning it emits and goes on.
pub type Reasons = &'static [(i32, i32, &'static str)];

/// The multi-output stages: description, status reasons, status text with the item's id.
/// Lanes append at the end. A stage may change shapes and dtypes: its outputs are whatever its
/// description computes on the host from the inputs' shapes, dtypes and options (never from data).
const SUBJECT: &[(&str, Describe, Reasons, Message)] = &[
    (
        "AcquiredMeasurement",
        acquired::describe,
        acquired::REASONS,
        acquired::message,
    ),
    (
        "ComplementaryRepMasking",
        rep::describe,
        rep::REASONS,
        rep::message,
    ),
    row!("ZNormalization", znorm),
    row!("Crop", crop_pad),
    row!("Pad", crop_pad),
    row!("CropOrPad", crop_pad),
    row!("CentredFit", centred_fit),
    row!("FixedScale", fixed_scale),
    row!("SlabToChannel", layout),
    row!("SelectMiddleSlice", layout),
    row!("ComplexToRealTransform", layout),
    row!("_EnsureMinimumSpatialSize", layout),
    row!("CoordinateGridTransform", layout),
    row!("CoilSubset", coil_keep),
    row!("CoilDropout", coil_keep),
    row!("_KSpaceToInputTransform", kspace_input),
    row!("NoiseGateTransform", noise_gate),
    row!("KeptMeasurementCheck", kept),
    row!("KSpaceTruncation", truncation),
    row!("Degrade", degrade),
    row!("Sim2RankDegradationTransform", sim2rank),
    row!("DigitalTwinDegradation", digital_twin),
    row!("NonCartesianSimulationTransform", non_cartesian),
    row!("MRFSpiralTrajectorySimulation", mrf_spiral),
    row!("SliceProfileTransform", slice_profile),
    row!("ResolutionDegradation", resolution),
    row!("RandomB0Distortion", b0_distortion),
    row!("HardwareUnwarp", hardware_unwarp),
    row!("SimulateULFFromQMaps", qmap_ulf),
    row!("NufftAdjointRecon", nufft_recon),
    ("ConcatRole", concat::concat_role, NONE, silent),
    ("ContrastViews", heads::contrast_views, NONE, silent),
    ("FederatedPair", heads_rep::federated_pair, NONE, silent),
    (
        "RepetitionLayout",
        heads_rep::repetition_layout,
        NONE,
        silent,
    ),
    (
        "RefuseSpatialAugmentationOfPaddedSlice",
        checks::refuse_padded,
        checks::REASONS,
        checks::message,
    ),
    (
        "PhaseResidualTransform",
        checks::phase_residual,
        NONE,
        silent,
    ),
    ("RepetitionAverage", rep_nex::average, NONE, silent),
    ("RepetitionTarget", rep_nex::target, NONE, silent),
    ("RepetitionRegister", rep_shift::describe, NONE, silent),
    ("BundleMultiEcho", echoes::describe, NONE, silent),
    ("PhysicsSynchronization", fft_heads::sync, NONE, silent),
    ("ScoutAcquisitionTransform", fft_heads::scout, NONE, silent),
    ("B0FromEcho", b0::describe, NONE, silent),
    ("MetaTaskUndersample", meta_task::describe, NONE, silent),
    ("SyntheticMarkerTransform", marker::describe, NONE, silent),
    row!("_ResampleToReferenceTransform", resample_ref),
    row!("AcquiredNoisePower", noise_power),
    row!("CoilWhitening", whiten),
    row!("SVDCoilCompressionOnInput", compress),
    row!("CoilCombineTransform", combine),
    row!("ESPIRiTSensitivityTransform", espirit),
    (
        "HomomorphicBiasFieldDecomposition",
        homomorphic::decomposition,
        NONE,
        silent,
    ),
    (
        "HomomorphicBiasFieldCorrection",
        homomorphic::correction,
        NONE,
        silent,
    ),
    (
        "SmartGeometricStandardization",
        smart::describe,
        NONE,
        silent,
    ),
    ("GraphEncodingTransform", graph::describe, NONE, silent),
    ("JointKSpaceImageRotation", joint::describe, NONE, silent),
    (
        "OperatorConsistentAugmentation",
        operator::describe,
        NONE,
        silent,
    ),
    row!("Resample", resample),
    row!("Resize", resize),
    row!("ForegroundMaskExtractor", foreground),
    row!("Affine", affine_check),
    row!("RandomAffine", affine_check),
    row!("RescaleIntensity", rescale_mask),
    row!("DoubleAngleB1", double_angle),
    row!("PhysicsInformedMasking", physics_mask),
    row!("RetrospectiveImageUndersampling", undersample),
    row!("KSpaceNormalizationTransform", kspace_norm),
    row!("SfcConformalFmriKeys", sfc_keys),
    row!("ImageNormalizationTransform", image_norm),
];

/// The reasons of a stage that checks no data.
const NONE: Reasons = &[];

fn silent(code: i32, m: &MsgCtx) -> String {
    format!(
        "{}: status {code} from a stage that reports none",
        m.file_id
    )
}

/// The multi-output stage names that have a description.
pub fn names() -> Vec<&'static str> {
    SUBJECT.iter().map(|s| s.0).collect()
}

/// The plan of `call`, or `None` when `call.name` is not a multi-output stage.
pub fn describe(call: &Call) -> Result<Option<Plan>> {
    check_items(call)?;
    match SUBJECT.iter().find(|s| s.0 == call.name) {
        Some(s) => {
            let p = (s.1)(call)?;
            owes_reasons(call.name, &p, s.2)?;
            Ok(Some(p))
        }
        None => Ok(None),
    }
}

/// A plan that writes a status must name the reasons its codes stand for, as ranges that do not
/// overlap and lie wholly on one side of 0 (errors from 1 up, warnings from -1 down).
fn owes_reasons(name: &str, p: &Plan, r: Reasons) -> Result<()> {
    if p.status && r.is_empty() {
        return Err(Error::Value(format!(
            "{name} writes a status and lists no reason"
        )));
    }
    let mut sorted: Vec<_> = r.to_vec();
    sorted.sort_by_key(|x| x.0);
    for (i, &(lo, hi, _)) in sorted.iter().enumerate() {
        if hi < lo || (lo..=hi).contains(&0) {
            return Err(Error::Value(format!(
                "{name}: reason range {lo}..={hi} is empty or holds 0"
            )));
        }
        if let Some(&(next, _, _)) = sorted.get(i + 1).filter(|n| n.0 <= hi) {
            return Err(Error::Value(format!(
                "{name}: reason ranges {lo}..={hi} and {next}.. overlap"
            )));
        }
    }
    Ok(())
}

/// The reason for status `code` of stage `name`; a code outside every range raises.
pub fn reason(name: &str, code: i32) -> Result<&'static str> {
    reasons(name)
        .iter()
        .find(|(lo, hi, _)| (*lo..=*hi).contains(&code))
        .map(|r| r.2)
        .ok_or_else(|| {
            Error::Value(format!(
                "{name}: status code {code} is in none of the stage's reason ranges"
            ))
        })
}

/// The host's text for status `code` of item `file_id` under stage `name`.
pub fn message(name: &str, code: i32, m: &MsgCtx) -> String {
    match SUBJECT.iter().find(|s| s.0 == name) {
        Some(s) => (s.3)(code, m),
        None => format!("{name}: status {code}"),
    }
}

/// The per-item stamps stage `name` reads under `items`' options (keys named by an option, so
/// not among the batch's standing meta keys): the caller hands each over as item meta.
pub fn stamps(name: &str, items: &[Vec<(String, Meta)>]) -> Result<Vec<String>> {
    match name {
        "CoilCombineTransform" => coil_head::stamps(items),
        "SyntheticLesionTransform" => Ok(LESION_INPUTS.map(str::to_owned).to_vec()),
        "DigitalTwinDegradation" => Ok(vec![EXTENT.to_owned()]),
        _ => Ok(Vec::new()),
    }
}

/// The status codes stage `name` writes, with their reasons (empty: it reports none).
pub fn reasons(name: &str) -> Reasons {
    SUBJECT.iter().find(|s| s.0 == name).map_or(&[], |s| s.2)
}

/// The degenerate plan of a single-output transform on `image`.
pub fn single(call: &Call) -> Result<Plan> {
    check_items(call)?;
    let x = input(call, call.image)?;
    Ok(Plan {
        reads: vec![call.image.into()],
        outputs: vec![Output {
            key: call.image.into(),
            shape: x.shape.clone(),
            dtype: x.dtype,
        }],
        ..Plan::default()
    })
}

fn check_items(call: &Call) -> Result<()> {
    let b = batch(call)?;
    for (what, n) in [("option sets", call.items.len()), ("meta", call.meta.len())] {
        if n != b && !(what == "meta" && n == 0) {
            return Err(Error::Value(format!("{n} item {what} for a batch of {b}")));
        }
    }
    Ok(())
}

/// A gather map as the device table: the fill position (`FILL`) as -1.
pub(crate) fn device_map(m: &[isize]) -> Vec<i32> {
    m.iter().map(|&v| v.max(-1) as i32).collect()
}

/// The batch size every input shares.
pub(crate) fn batch(call: &Call) -> Result<usize> {
    let mut b = None;
    for (k, t) in call.inputs {
        let n = *t.shape.first().ok_or_else(|| {
            Error::Value(format!(
                "{k} is 0-d; a batch entry leads with its batch axis"
            ))
        })?;
        if b.is_some_and(|b| b != n) {
            return Err(Error::Value(format!("{k} has batch {n}, the others {b:?}")));
        }
        b = Some(n);
    }
    b.ok_or_else(|| Error::Value(format!("{}: the batch holds no tensor", call.name)))
}

/// The input at `key`, or the stage's own refusal when it is absent.
pub(crate) fn input<'a>(call: &'a Call, key: &str) -> Result<&'a TensorDesc> {
    call.inputs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, t)| t)
        .ok_or_else(|| Error::Key(format!("{}: the batch has no {key:?}", call.name)))
}

pub(crate) fn has(call: &Call, key: &str) -> bool {
    call.inputs.iter().any(|(k, _)| k == key)
}

/// An image entry as `[B, C, X, Y, Z]`: 5-D as is, 4-D with `Z = 1`; anything else raises.
pub(crate) fn image5(name: &str, key: &str, t: &TensorDesc) -> Result<[usize; 5]> {
    let s = &t.shape;
    let d: [usize; 5] = match s.len() {
        5 => [s[0], s[1], s[2], s[3], s[4]],
        4 => [s[0], s[1], s[2], s[3], 1],
        _ => {
            return Err(Error::Unsupported(format!(
                "{name}: {key} of shape {s:?} is not a batch of images; the device takes \
                 (B, C, X, Y, Z) or (B, C, X, Y)"
            )));
        }
    };
    if d.contains(&0) || d.iter().any(|&n| u32::try_from(n).is_err()) {
        return Err(Error::Value(format!(
            "{name}: {key} of shape {s:?} must have every dimension in [1, 2^32)"
        )));
    }
    Ok(d)
}

/// A per-item mask output of `x`'s rank: `(B, 1, X, Y, Z)` or `(B, 1, X, Y)`.
pub(crate) fn mask_like(key: &str, x: &TensorDesc) -> Output {
    let mut shape = x.shape.clone();
    shape[1] = 1;
    Output {
        key: key.into(),
        shape,
        dtype: DType::F32,
    }
}

pub(crate) fn same_as(key: &str, x: &TensorDesc) -> Output {
    Output {
        key: key.into(),
        shape: x.shape.clone(),
        dtype: x.dtype,
    }
}

/// Item `k`'s non-tensor entry `key`.
pub(crate) fn meta<'a>(call: &'a Call, k: usize, key: &str) -> Option<&'a Meta> {
    call.meta
        .get(k)?
        .iter()
        .find(|(n, _)| n == key)
        .map(|(_, v)| v)
}

/// `S` from one item's options through the stage's own `Spec` and build (an absent
/// `include`/`exclude` is `None`: the device item is the selected image). The one option reader
/// of every backend.
pub fn build<S: StageSpec>(o: Vec<(String, Meta)>) -> Result<S> {
    build_with(o, &[])
}

/// [`build`] with the item's resources (core handles) beside its options.
pub fn build_with<S: StageSpec>(mut o: Vec<(String, Meta)>, res: &[(String, Res)]) -> Result<S> {
    default_select(&mut o, &S::SPEC.names());
    let a = Args::with_resources(&S::SPEC, &o, res)?;
    Ok(S::build(&a)?)
}

/// An absent `include`/`exclude` of `declared` is `None`.
fn default_select(o: &mut Vec<(String, Meta)>, declared: &[&str]) {
    for sel in SELECT_OPTIONS.map(|s| s.name) {
        if declared.contains(&sel) && !o.iter().any(|(n, _)| n == sel) {
            o.push((sel.into(), Meta::None));
        }
    }
}

/// The one value of `field` every item's built stage gives (a launch parameter of the batch).
pub(crate) fn built_shared<S: StageSpec, T: PartialEq + std::fmt::Debug>(
    call: &Call,
    field: impl Fn(&S) -> T,
) -> Result<T> {
    let mut out: Option<T> = None;
    for o in call.items {
        let v = field(&build::<S>(o.clone())?);
        match &out {
            Some(f) if *f != v => {
                return Err(Error::Unsupported(format!(
                    "{}: the items of one device call must share the stage's options, got {f:?} \
                     and {v:?}",
                    call.name
                )));
            }
            _ => out = Some(v),
        }
    }
    out.ok_or_else(|| Error::Value(format!("{}: no items", call.name)))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_images;
#[cfg(test)]
mod tests_layout;
#[cfg(test)]
mod tests_sfc_keys;
#[cfg(test)]
mod tests_single;

/// Item `k`'s kind of image `key` (`"intensity"`, `"label"`), when the batch carried the
/// collate's image dict.
pub fn image_kind<'a>(call: &'a Call, k: usize, key: &str) -> Option<&'a str> {
    match meta(call, k, &format!("{key}.type")) {
        Some(Meta::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// Whether batch entry `key` is an image, as the host's `images` lists them. A batch of bare
/// tensors says nothing about its entries, so each may be one.
pub fn is_image(call: &Call, key: &str) -> bool {
    let typed = |k: &str| image_kind(call, 0, k).is_some();
    typed(key) || !call.inputs.iter().any(|(k, _)| typed(k))
}

/// Refuses image `key` when it is not on the grid of the call's image: a gather's maps serve one
/// grid, and leaving the image as it was would not be what the host does.
pub fn off_grid(call: &Call, key: &str, t: &TensorDesc) -> Result<()> {
    let x = input(call, call.image)?;
    if t.shape.get(2..) == x.shape.get(2..) {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "{} on the device moves images on one grid, and {key:?} {:?} is not on that of {:?} {:?}",
        call.name, t.shape, call.image, x.shape
    )))
}

/// Item `k`'s host copy of image `key`'s affine (row-major), when the batch carried one.
pub fn host_affine(call: &Call, k: usize, key: &str) -> Result<Option<[[f64; 4]; 4]>> {
    let bad = || Error::Value(format!("{}: {key}.affine is not 16 numbers", call.name));
    let v: Vec<f64> = match meta(call, k, &format!("{key}.affine")) {
        None => return Ok(None),
        Some(Meta::List(v) | Meta::Tuple(v)) => (v.iter())
            .map(|m| match m {
                Meta::Float(x) => Ok(*x),
                Meta::Int(x) => Ok(*x as f64),
                _ => Err(bad()),
            })
            .collect::<Result<_>>()?,
        Some(Meta::Floats { values, .. }) => values.clone(),
        Some(_) => return Err(bad()),
    };
    if v.len() != 16 {
        return Err(bad());
    }
    Ok(Some(std::array::from_fn(|r| {
        std::array::from_fn(|c| v[4 * r + c])
    })))
}
