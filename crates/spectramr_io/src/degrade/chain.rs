//! An ordered, compounded degradation chain with a fixed severity per axis
//! (`degradation_chain.DegradationChain`): the fitted object `[(axis, theta, options), ...]`,
//! checked once at construction (axis, θ, the link's options against its kernel's spec, and the
//! inputs the caller declares it will have) and applied link by link with [`apply`], each link
//! seeded as `derive_axis_seed(seed, axis)`. A link's options are the axis kwargs of one
//! `apply_degradation` call (`apply_degradation(axis, x, theta, seed, **options)`).
//!
//! The chain lifts a real input to complex once, runs every link complex in, complex out (the
//! owner does not re-match the domain between links) and writes `|y|` at the end, so a link's
//! output is bitwise a single `degrade::apply` of the previous one. Noise draws are the native
//! stream's, equal to torch's in distribution only. Peak memory: two complex buffers of the
//! input's length (three for a real input's lift).

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::kernels::math::elementwise::{magnitude_threads, map_chunks};
use super::chain_check::{Available, ChainError, check_link, check_requirements};
use super::chain_options::check_options;
use super::inputs::{Input, Inputs, Values};
use super::table::{self, Source};
use super::{C32, Call, Data, DataMut, Draws};

/// One degradation at one severity, with the axis kwargs it runs with (none: the kernel's own).
#[derive(Clone, Debug, PartialEq)]
pub struct ChainLink {
    pub axis: String,
    pub theta: f64,
    pub options: Vec<(String, Meta)>,
}

impl ChainLink {
    pub fn new(axis: impl Into<String>, theta: f64) -> Self {
        Self {
            axis: axis.into(),
            theta,
            options: Vec::new(),
        }
    }

    pub fn with_options(mut self, options: Vec<(String, Meta)>) -> Self {
        self.options = options;
        self
    }
}

/// A link as the device chain reads it: borrowed axis, severity and options.
#[derive(Clone, Copy, Debug)]
pub struct LinkRef<'a> {
    pub axis: &'a str,
    pub theta: f64,
    pub options: &'a [(String, Meta)],
}

impl ChainLink {
    pub fn as_ref(&self) -> LinkRef<'_> {
        LinkRef {
            axis: &self.axis,
            theta: self.theta,
            options: &self.options,
        }
    }
}

/// The twin's config block this chain replays as (`to_digital_twin_config`).
#[derive(Clone, Debug, PartialEq)]
pub struct TwinConfig {
    pub enabled: bool,
    pub progressive_degradations: Vec<String>,
    /// `(axis, (low, high))` in order: every native stage pinned to `(0, 0)` first, then the links.
    pub degradation_ranges: Vec<(String, (f64, f64))>,
}

#[derive(Clone, Debug)]
pub struct DegradationChain {
    links: Vec<ChainLink>,
    available: Available,
}

/// The caller's inputs a link declares, plus the owners' unknown voxel (`voxel_mm` stated
/// absent) unless given: the chain passes no kwargs, so the default 2-D geometry has none.
pub(crate) fn link_inputs(axis: &str, given: &[Input]) -> Result<Inputs> {
    let declared = table::lookup(Source::Registry, axis)?.inputs;
    let mut v: Vec<Input> = given
        .iter()
        .filter(|i| declared.contains(&i.name.as_str()))
        .cloned()
        .collect();
    if declared.contains(&"voxel_mm") && !v.iter().any(|i| i.name == "voxel_mm") {
        v.push(Input {
            name: "voxel_mm".into(),
            shape: vec![],
            values: Values::None,
        });
    }
    Inputs::new(v)
}

impl DegradationChain {
    /// Refuses an empty chain, an unknown, native-only or dual-bank axis, a θ outside `[0, 1]`, a
    /// refused registry axis, an option the axis does not take or its kernel refuses, and a
    /// requirement `available` does not list.
    pub fn new(
        links: Vec<ChainLink>,
        available: Available,
    ) -> std::result::Result<Self, ChainError> {
        if links.is_empty() {
            return Err(
                Error::Value("a DegradationChain must have at least one link".into()).into(),
            );
        }
        for l in &links {
            check_link(&l.axis, l.theta)?;
            check_options(&l.axis, &l.options)?;
        }
        for l in &links {
            check_requirements(&l.axis, &available)?;
        }
        Ok(Self { links, available })
    }

    pub fn links(&self) -> &[ChainLink] {
        &self.links
    }

    pub fn axes(&self) -> Vec<&str> {
        self.links.iter().map(|l| l.axis.as_str()).collect()
    }

    pub fn thetas(&self) -> Vec<f64> {
        self.links.iter().map(|l| l.theta).collect()
    }

    /// Same axes, new severities: the fitter's per-iteration constructor.
    pub fn with_thetas(&self, thetas: &[f64]) -> std::result::Result<Self, ChainError> {
        if thetas.len() != self.links.len() {
            return Err(Error::Value(format!(
                "thetas length {} does not match the chain's {} links",
                thetas.len(),
                self.links.len()
            ))
            .into());
        }
        let links = self
            .links
            .iter()
            .zip(thetas)
            .map(|(l, &theta)| ChainLink { theta, ..l.clone() })
            .collect();
        Self::new(links, self.available.clone())
    }

    /// The chain as `DigitalTwinConfig` fields: every native stage pinned to `(0, 0)` first, so
    /// the twin's own stages are silent on replay, then each link at `(theta, theta)`.
    pub fn to_digital_twin_config(&self) -> TwinConfig {
        let mut native = table::names(Source::Twin);
        native.sort_unstable();
        let pins = native.into_iter().map(|n| (n.to_owned(), (0.0, 0.0)));
        let links = self
            .links
            .iter()
            .map(|l| (l.axis.clone(), (l.theta, l.theta)));
        TwinConfig {
            enabled: true,
            progressive_degradations: self.links.iter().map(|l| l.axis.clone()).collect(),
            degradation_ranges: pins.chain(links).collect(),
        }
    }

    /// Compound every link onto `x` (`(B, C, H, W)` as `shape`) and write `|y|` to `out`.
    /// `inputs` are shared by the links that declare them.
    pub fn apply(
        &self,
        shape: [usize; 4],
        x: Data,
        seed: i128,
        inputs: &[Input],
        threads: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let n = x_len(&x);
        if out.len() != n {
            return Err(Error::Value(format!(
                "out holds {} values, x {n}",
                out.len()
            )));
        }
        let lifted;
        let src: &[C32] = match x {
            Data::Complex(s) => s,
            Data::Real(s) => {
                let mut z = vec![C32::new(0.0, 0.0); n];
                map_chunks(s, &mut z, threads, |a, d| {
                    d.iter_mut()
                        .zip(a)
                        .for_each(|(o, &v)| *o = C32::new(v, 0.0));
                })?;
                lifted = z;
                &lifted
            }
        };
        let zero = vec![C32::new(0.0, 0.0); n];
        let mut bufs = [
            zero.clone(),
            if self.links.len() > 1 {
                zero
            } else {
                Vec::new()
            },
        ];
        for (i, l) in self.links.iter().enumerate() {
            let call = Call {
                source: Source::Registry,
                name: &l.axis,
                shape,
                theta: l.theta,
                master_seed: Some(seed),
                threads,
                pool: None,
                chain: &[],
            };
            let ins = link_inputs(&l.axis, inputs)?;
            let (lo, hi) = bufs.split_at_mut(1);
            let (s, d): (&[C32], &mut [C32]) = match (i, i % 2) {
                (0, _) => (src, &mut lo[0]),
                (_, 1) => (&lo[0], &mut hi[0]),
                _ => (&hi[0], &mut lo[0]),
            };
            super::apply(
                &call,
                Data::Complex(s),
                DataMut::Complex(d),
                &l.options,
                &Draws::default(),
                &ins,
            )?;
        }
        magnitude_threads(&bufs[(self.links.len() - 1) % 2], out, threads)
    }
}

fn x_len(x: &Data) -> usize {
    match x {
        Data::Complex(s) => s.len(),
        Data::Real(s) => s.len(),
    }
}
