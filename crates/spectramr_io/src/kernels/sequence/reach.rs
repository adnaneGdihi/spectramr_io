//! What [`super::places`] is told of a period and of the object: moments, bounds and tolerances.

/// How far off a coherence may be at most: the largest coordinates of a cell (m), and by how much its
/// off-resonance differs between poses (Hz).
#[derive(Clone, Copy, Debug)]
pub struct Reach {
    pub m: [f64; 3],
    pub hz: f64,
}

/// When coherences share a place.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rule {
    /// The amplitude (of the equilibrium) times radians that one place may stand in for another.
    pub split: f64,
    /// Only what lies at 0 exactly joins the place at rest there, so no hop is `both`.
    pub rest_apart: bool,
}

/// One period as the object sees it: the moments turned into its frame, its pose and its length.
pub(super) struct Seen {
    pub q: [f64; 4],
    pub m1: [f64; 3],
    pub b: f64,
    pub dt: f64,
    pub pose: usize,
}

/// What bounds the amplitude a hop carries: the largest of every slot of every place, the slowest
/// decays (transverse, stored) and the smallest ADC.
pub(super) struct Bounds<'a> {
    pub size: &'a [[f32; 3]],
    pub decay: [f64; 2],
    pub adc: f64,
}
