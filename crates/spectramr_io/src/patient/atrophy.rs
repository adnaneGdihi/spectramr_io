//! Brain atrophy of dementia: wide ventricles and sulci, a thinner cortex, and hippocampi that shrink the most
//! with the temporal horns widening beside them. A frontal and a posterior pattern spare the hippocampus and widen
//! the frontal horns or the atria instead; the sulci widen everywhere. Every rate is an assumption: a severity of 0.8 takes 24 % of the hippocampus.

/// Shares of the healthy sizes of the same patient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loss {
    pub ventricle: f64,
    /// Width of the frontal horns and of the atria over what `ventricle` makes them.
    pub horns: [f64; 2],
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
            horns: [1.0; 2],
            sulcus: 1.0,
            cortex: 1.0,
            hippocampus: 1.0,
            sunk: 0.0,
        }
    }
}

/// Where the loss is largest; the first is that of a patient who gives none.
pub const PATTERNS: [&str; 3] = ["temporal", "frontal", "posterior"];

pub(super) fn loss(s: f64, pattern: Option<&str>) -> Loss {
    let temporal = Loss {
        ventricle: 1.0 + 0.7 * s,
        horns: [1.0; 2],
        sulcus: 1.0 + 0.5 * s,
        cortex: 1.0 - 0.12 * s,
        hippocampus: 1.0 - 0.3 * s,
        sunk: 1.5 * s,
    };
    let spared = Loss {
        hippocampus: 1.0 - 0.1 * s,
        ..temporal
    };
    match pattern {
        Some("frontal") => Loss {
            horns: [1.0 + 0.25 * s, 1.0 - 0.2 * s],
            ..spared
        },
        Some("posterior") => Loss {
            horns: [1.0 - 0.2 * s, 1.0 + 0.25 * s],
            ..spared
        },
        _ => temporal,
    }
}
