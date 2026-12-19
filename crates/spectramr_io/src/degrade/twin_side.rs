//! The twin's side outputs on the host: what `DigitalTwinSimulator` keeps as `last_b0_field`,
//! `last_pe_shift_field` and `last_undersampling_mask` after a call, collected only when asked.
//! `last_elastic_displacement_px` has no producer: the plane twin refuses `motion_type=elastic`.

use super::C32;
use super::geometric::Field2;
use super::markers::{Embedded, MarkerSpec};

/// Coil maps `(data (Bc, C, H, W), Bc)`.
pub type Coil = (Vec<C32>, usize);
/// The markers to embed and the coil maps they are scaled by.
pub type Markers = (MarkerSpec, Option<Coil>);

#[derive(Default)]
pub struct TwinSide {
    /// Collect the outputs (off: no copy is made).
    pub want: bool,
    /// The applied B0 field `(slices, H, W)` in Hz and the PE shift in pixels; `b0_distortion`.
    pub b0: Field2,
    pub b0_fired: bool,
    /// The kept-line mask `(H)` of `undersampling` (the owner's `(1, 1, H, 1)`).
    pub mask: Option<Vec<f32>>,
    /// `degradation_only=False`: embed these markers (and the coil maps `(data, Bc)`) after the
    /// motion stage. The outputs are `marker_prior` and `joint_clean`.
    pub markers: Option<Markers>,
    pub prior: Option<Embedded>,
    pub joint_clean: Option<Vec<C32>>,
}

impl TwinSide {
    pub fn wanted() -> Self {
        Self {
            want: true,
            ..Self::default()
        }
    }
}
