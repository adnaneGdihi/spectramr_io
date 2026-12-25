//! T1 and T2 of the brain tissues at any field of [`FIELDS`]: the measured value at a measured
//! field, a power law between two of them, and an extrapolated power law outside. The 1.5 T and
//! 3 T points are those of [`super::tissue`]. T2 points come from different sequences, so a step
//! between two fields can be the method and not the field. `docs/patient-twin.md` lists sources.

use super::tissue::*;

/// The fields a brain is rendered at, T.
pub const FIELDS: (f64, f64) = (0.006, 11.7);
/// The field of the measured knee values, T; below it they are extrapolated.
pub const KNEE_FIELD: f64 = 3.0;

struct Curve {
    /// `(field, ms, reference)` below 1.5 T and above 3 T, ascending.
    low: &'static [(f64, f64, &'static str)],
    high: &'static [(f64, f64, &'static str)],
    /// Exponent of the field below the first and above the last point.
    slope: (f64, f64),
}

const OREILLY: &str = "O'Reilly 2022";
const JORDANOVA: &str = "Jordanova 2023";
const MULTI: &str = "64 mT multicentre, 10.1162/imag.a.916";
const ZHU: &str = "Zhu 2014, n = 2";

/// `[T1, T2]`. The slopes are Bottomley 1984 below, Rooney 2007 above for T1; below the lowest T2
/// point T2 is held, above the highest it follows Zhu's spin echoes at 7 T and 9.4 T.
const WHITE: [Curve; 2] = [
    Curve {
        low: &[(0.05, 275.0, OREILLY), (0.064, 290.0, MULTI)],
        high: &[(7.0, 1126.0, "Wright 2008")],
        slope: (0.3477, 0.382),
    },
    Curve {
        low: &[(0.064, 81.0, JORDANOVA)],
        high: &[(7.0, 37.0, ZHU)],
        slope: (0.0, -0.83),
    },
];
const GREY: [Curve; 2] = [
    Curve {
        low: &[(0.05, 327.0, OREILLY), (0.064, 332.0, MULTI)],
        high: &[(7.0, 1939.0, "Wright 2008")],
        slope: (0.3082, 0.376),
    },
    Curve {
        low: &[(0.064, 108.0, JORDANOVA)],
        high: &[(7.0, 43.0, ZHU)],
        slope: (0.0, -0.70),
    },
];
const FLUID_CSF: [Curve; 2] = [
    Curve {
        low: &[(0.05, 3695.0, OREILLY), (0.2, 4300.0, "Rooney 2007")],
        high: &[(7.0, 4300.0, "Rooney 2007")],
        slope: (0.0, 0.0),
    },
    Curve {
        low: &[(0.05, 1584.0, OREILLY)],
        high: &[(7.0, 1050.0, "Spijkerman 2018")],
        slope: (0.0, -0.76),
    },
];

fn curves(tissue: usize) -> Option<&'static [Curve; 2]> {
    match u8::try_from(tissue).ok()? {
        CORTEX | DEEP | CB_GREY => Some(&GREY),
        WHITE_MATTER | CB_WHITE => Some(&WHITE),
        CSF | VENTRICLE => Some(&FLUID_CSF),
        _ => None,
    }
}

const WHITE_MATTER: u8 = super::tissue::WHITE;

/// `[T1, T2]` of `TISSUES[tissue]` at `field`. A tissue without a curve keeps its 3 T value, as an
/// assumption when `field` is another one.
pub fn relaxation(tissue: usize, field: f64) -> [V; 2] {
    let t = &TISSUES[tissue];
    let Some(curves) = curves(tissue) else {
        let held = |v: V| if field == 3.0 { v } else { a(v.0) };
        return [held(t.v[0]), held(t.v[1])];
    };
    std::array::from_fn(|q| {
        let at_low = t.low.map_or(t.v[q], |low| low[q]);
        let c = &curves[q];
        let own = [(1.5, at_low.0, at_low.2), (3.0, t.v[q].0, t.v[q].2)];
        let points: Vec<_> = c.low.iter().chain(&own).chain(c.high).collect();
        let power = |p: &(f64, f64, _), n: f64| p.1 * (field / p.0).powf(n);
        let (first, last) = (points[0], points[points.len() - 1]);
        if let Some(p) = points.iter().find(|p| p.0 == field) {
            s(p.1, p.2)
        } else if field < first.0 {
            V(power(first, c.slope.0), Status::Extrapolated, first.2)
        } else if field > last.0 {
            V(power(last, c.slope.1), Status::Extrapolated, last.2)
        } else {
            let i = points.partition_point(|p| p.0 < field);
            let (l, r) = (points[i - 1], points[i]);
            d(power(l, (r.1 / l.1).ln() / (r.0 / l.0).ln()), l.2)
        }
    })
}

/// Exponent of the field in a knee tissue's T1: Bottomley 1984 for muscle and adipose tissue,
/// borrowed from them or from fluid (flat) for the rest.
fn knee_exponent(tissue: u8) -> (f64, Status) {
    match tissue {
        MUSCLE => (0.4203, Status::Extrapolated),
        FAT => (0.1743, Status::Extrapolated),
        MARROW => (0.1743, Status::Assumption),
        FLUID => (0.0, Status::Assumption),
        _ => (0.4203, Status::Assumption),
    }
}

/// `[T1, T2]` of a knee tissue at `field`: the 3 T T1 times `(field / 3)^n`, T2 held.
pub fn knee(tissue: usize, field: f64) -> [V; 2] {
    let t = &TISSUES[tissue];
    if field == KNEE_FIELD {
        return [t.v[0], t.v[1]];
    }
    let (n, status) = knee_exponent(u8::try_from(tissue).unwrap_or(0));
    let reference = match status {
        Status::Assumption => "",
        _ => "Bottomley 1984",
    };
    let t1 = t.v[0].0 * (field / KNEE_FIELD).powf(n);
    [V(t1, status, reference), a(t.v[1].0)]
}

/// [`status`], or that of the knee's values.
pub fn status_of(of_knee: bool, field: f64) -> Status {
    if !of_knee || field == KNEE_FIELD {
        return status(field);
    }
    Status::Assumption
}

/// The weakest status of the brain values at `field`, for the record of a patient.
pub fn status(field: f64) -> Status {
    let all = (0..N_TISSUE).filter(|&t| curves(t).is_some());
    all.flat_map(|t| relaxation(t, field))
        .map(|v| v.1)
        .max_by_key(|s| *s as u8)
        .unwrap_or(Status::Assumption)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measured_fields_return_the_measured_value() {
        let white = usize::from(WHITE_MATTER);
        for (field, t1, t2) in [(0.064, 290.0, 81.0), (1.5, 646.0, 72.0), (3.0, 832.0, 79.6)] {
            let [a, b] = relaxation(white, field);
            assert_eq!((a.0, b.0, a.1), (t1, t2, Status::Source));
        }
    }

    #[test]
    fn t1_rises_with_the_field_and_the_ends_are_extrapolated() {
        for t in [CORTEX, WHITE_MATTER] {
            let mut last = 0.0;
            for field in [0.006, 0.05, 0.064, 0.3, 1.5, 2.0, 3.0, 5.0, 7.0, 11.7] {
                let v = relaxation(usize::from(t), field)[0];
                assert!(v.0 > last, "tissue {t} at {field} T: {} after {last}", v.0);
                last = v.0;
            }
        }
        for (field, want) in [
            (0.006, Status::Extrapolated),
            (0.3, Status::Derived),
            (3.0, Status::Source),
            (11.7, Status::Extrapolated),
        ] {
            assert_eq!(status(field), want, "{field} T");
        }
    }

    #[test]
    fn a_tissue_without_a_curve_is_an_assumption_off_3_t() {
        assert_eq!(relaxation(usize::from(FAT), 3.0)[0].1, Status::Source);
        let fat = relaxation(usize::from(FAT), 0.064)[0];
        assert_eq!((fat.0, fat.1), (404.0, Status::Assumption));
    }
}
