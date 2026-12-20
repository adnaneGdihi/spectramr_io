//! The head mount of `CoilCombineTransform` as a stage: which domain the source serves the head
//! (`Served`), and `CoilHead`, which runs `coil_head::apply` (or its phase-reference, scaled or
//! grouped variant) once per buffer over the keys the subject holds.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::Result;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::{Array, Domain, Subject};
use super::super::stage::{Stage, StageCtx};
use super::coil_head::{HeadMode, apply};

/// What the source serves the head, declared on its row: always k-space (`kspace`), always the
/// image domain (`image`: a recon head before it), or k-space unless the subject holds the named
/// image key (`by_image_key`: fastMRI, whose file without k-space serves its image under every
/// key).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Served {
    KSpace,
    Image,
    ByImageKey(String),
}

impl Served {
    pub const NAMES: [&str; 3] = ["kspace", "image", "by_image_key"];

    fn is_kspace(&self, s: &Subject<'_>) -> bool {
        match self {
            Served::KSpace => true,
            Served::Image => false,
            Served::ByImageKey(key) => !s.contains(key),
        }
    }
}

/// The head mount of `CoilCombineTransform`: the mode on each of `keys` the subject holds, in the
/// domain `served` declares. Keys over one buffer (the dataset's `input`/`target` links) are
/// processed once and get copies of that result; the domain follows the dtype served.
pub struct CoilHead {
    pub mode: HeadMode,
    pub keys: Vec<String>,
    pub served: Served,
    pub plan: PrecisionPlan,
    /// The options of `PhaseReferenceRss`; given under that mode only.
    pub phase_ref: Option<super::coil_head_phase_ref::PhaseRef>,
    /// Private stamps dividing each key's RSS under `RssImage` (`coil_head_scale`); else empty.
    pub divisors: Vec<String>,
    /// `rss_image` per coil-major group, the `[C, G]` read from this metadata (`coil_head_groups`).
    /// Never given with `divisors` (refused in `combine_spec`).
    pub layout_key: Option<String>,
}

/// What identifies an array's buffer: its address, length and dtype.
type BufferId = (usize, usize, DType);

fn buffer_id(a: &Array<'_>) -> BufferId {
    (a.bytes().as_ptr() as usize, a.nbytes(), a.dtype())
}

pub(super) fn put(s: &mut Subject<'_>, key: &str, out: Array<'static>) -> Result<()> {
    let image = s.image_mut(key)?;
    image.domain = if out.dtype().is_complex() {
        Domain::KSpace
    } else {
        Domain::Image
    };
    image.replace_data(out)
}

impl Stage for CoilHead {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        if self.mode == HeadMode::None {
            return Ok(());
        }
        if let (HeadMode::PhaseReferenceRss, Some(p)) = (self.mode, &self.phase_ref) {
            return super::coil_head_phase_ref::apply(s, &self.keys, p, &self.plan);
        }
        let is_kspace = self.served.is_kspace(s);
        if !self.divisors.is_empty() {
            let (keys, by) = (&self.keys, &self.divisors);
            return super::coil_head_scale::apply(s, keys, by, is_kspace, &self.plan);
        }
        let layout = match &self.layout_key {
            Some(k) => Some(super::coil_head_groups::take_layout(s, k)?),
            None => None,
        };
        let mut groups: Vec<(BufferId, Vec<usize>, Vec<&str>)> = Vec::new();
        for key in self.keys.iter().filter(|k| s.contains(k)) {
            let data = s.image(key)?.data();
            let (id, shape) = (buffer_id(data), data.shape().to_vec());
            match groups
                .iter_mut()
                .find(|(i, sh, _)| *i == id && *sh == shape)
            {
                Some((_, _, keys)) => keys.push(key),
                None => groups.push((id, shape, vec![key])),
            }
        }
        for (_, _, keys) in groups {
            let a = s.image_mut(keys[0])?.take_data()?.into_owned();
            let mut out = match layout {
                Some(cg) => super::coil_head_groups::grouped(a, cg, is_kspace, &self.plan)?,
                None => apply(a, self.mode, is_kspace, &self.plan)?,
            };
            // Computed lanes write the canonical NaN (kernels/math/canon.rs); moved lanes keep theirs.
            if layout.is_some() || super::coil_head_axes::computes(self.mode) {
                out.canonical_nan();
            }
            for k in &keys[1..] {
                put(s, k, out.clone())?;
            }
            put(s, keys[0], out)?;
        }
        Ok(())
    }
}
