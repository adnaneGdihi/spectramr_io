//! Brain atrophy of dementia: wide ventricles and sulci, a thinner cortex, and hippocampi that shrink the most
//! with the temporal horns widening beside them. Every rate is an assumption: a severity of 0.8 takes 24 % of the hippocampus.

/// Shares of the healthy sizes of the same patient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loss {
    pub ventricle: f64,
    pub sulcus: f64,
    pub cortex: f64,
    /// Volume left of a hippocampus.
    pub hippocampus: f64,
    /// How far the surface of the brain has sunk, mm.
    pub sunk: f64,
}

impl Default for Loss {
    fn default() -> Self {
        Loss {
            ventricle: 1.0,
            sulcus: 1.0,
            cortex: 1.0,
            hippocampus: 1.0,
            sunk: 0.0,
        }
    }
}

pub(super) fn loss(s: f64) -> Loss {
    Loss {
        ventricle: 1.0 + 0.7 * s,
        sulcus: 1.0 + 0.5 * s,
        cortex: 1.0 - 0.12 * s,
        hippocampus: 1.0 - 0.3 * s,
        sunk: 1.5 * s,
    }
}
