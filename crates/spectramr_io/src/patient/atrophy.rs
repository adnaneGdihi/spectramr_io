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
    /// Volume left of the hippocampus on the negative and on the positive side of x.
    pub hippocampus: [f64; 2],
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
            hippocampus: [1.0; 2],
            sunk: 0.0,
        }
    }
}

/// Where the loss is largest; the first is that of a patient who gives none.
pub const PATTERNS: [&str; 3] = ["temporal", "frontal", "posterior"];

/// Water in the ventricles that does not get out: all of them wide, the brain pressed against the skull with narrow
/// sulci. At the most the lateral ventricles hold several times their volume, as the 73 ml on one side of
/// 10.3171/2017.8.jns17547 do. The other rates are assumptions.
pub(super) fn hydrocephalus(s: f64) -> Loss {
    Loss {
        ventricle: 1.3 + 1.2 * s,
        sulcus: 1.0 - 0.65 * s,
        cortex: 1.0 - 0.08 * s,
        sunk: -1.0 * s,
        ..Loss::default()
    }
}

/// The shrunken hippocampus of an epilepsy, on the side `side`, with a healthy other one.
pub(super) fn one_sided(s: f64, side: f64) -> Loss {
    let mut left = [1.0; 2];
    left[usize::from(side > 0.0)] = 1.0 - 0.6 * s;
    Loss {
        hippocampus: left,
        ..Loss::default()
    }
}

pub(super) fn loss(s: f64, pattern: Option<&str>) -> Loss {
    let temporal = Loss {
        ventricle: 1.0 + 0.7 * s,
        horns: [1.0; 2],
        sulcus: 1.0 + 0.5 * s,
        cortex: 1.0 - 0.12 * s,
        hippocampus: [1.0 - 0.3 * s; 2],
        sunk: 1.5 * s,
    };
    let spared = Loss {
        hippocampus: [1.0 - 0.1 * s; 2],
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
