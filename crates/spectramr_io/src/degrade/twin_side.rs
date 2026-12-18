//! The twin's side outputs on the host: what `DigitalTwinSimulator` keeps as `last_b0_field`,
//! `last_pe_shift_field` and `last_undersampling_mask` after a call, collected only when asked.
//! `last_elastic_displacement_px` has no producer: the plane twin refuses `motion_type=elastic`.

use super::geometric::Field2;

#[derive(Default)]
pub struct TwinSide {
    /// Collect the outputs (off: no copy is made).
    pub want: bool,
    /// The applied B0 field `(slices, H, W)` in Hz and the PE shift in pixels; `b0_distortion`.
    pub b0: Field2,
    pub b0_fired: bool,
    /// The kept-line mask `(H)` of `undersampling` (the owner's `(1, 1, H, 1)`).
    pub mask: Option<Vec<f32>>,
}

impl TwinSide {
    pub fn wanted() -> Self {
        Self {
            want: true,
            ..Self::default()
        }
    }
}
