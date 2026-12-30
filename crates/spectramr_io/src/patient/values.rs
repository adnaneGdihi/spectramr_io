//! A patient's material table: one row per (lesion state, tissue) of `t1_ms, t2_ms, pd,
//! adc mm^2/s, ppm, label, lesion`, and the flat listing of the values behind it.

use super::body::{FATTY_LIVER, N_BODY, N_BODY_STATE};
use super::draw::{Block, Draws};
use super::late::ENHANCING;
use super::organs::N_ORGAN;
use super::refuse;
use super::relaxation::{from_3t, relaxation};
use super::structure::{N_STRUCTURE, N_STRUCTURE_STATE};
use super::tissue::*;
use crate::core::error::Result;

/// float32 per material.
pub const COLS: usize = 7;
/// Deviations at which a patient's drawn value is clipped.
pub(super) const CLIP: f64 = 2.0;

pub struct Course {
    /// Hours since onset (acute stroke only).
    pub hours: f64,
    pub agent: bool,
    pub field_t: f64,
    /// The brain has its own field dependence; the rest scales from 3 T.
    pub brain: bool,
    /// A knee without `knee_adc` has no ADC map.
    pub no_adc: bool,
    /// Share of a fatty liver's proton density that is fat.
    pub fat_fraction: Option<f64>,
    /// Coefficient of variation of `t1, t2, pd, adc` between patients.
    pub cv: [f64; 4],
    /// Factors on T1, T2, PD and ADC of each tissue, as `PatientSpec` gives them.
    pub scale: Vec<[f64; 4]>,
}

/// The factors of every tissue from those `given` by name.
pub(super) fn scales(given: &[(String, [f64; 4])]) -> Result<Vec<[f64; 4]>> {
    let mut all = vec![[1.0; 4]; N_TISSUE];
    for (name, factors) in given {
        let Some(i) = TISSUES.iter().position(|t| t.name == name) else {
            return refuse(format!("tissue_scale: unknown tissue '{name}'"));
        };
        if !factors.iter().all(|v| v.is_finite() && *v > 0.0) {
            return refuse(format!(
                "tissue_scale: the factors of '{name}' must be positive, got {factors:?}"
            ));
        }
        for (old, new) in all[i].iter_mut().zip(factors) {
            *old *= new;
        }
    }
    Ok(all)
}

/// What the cells of a table hold: everything, or, of a patient whose liver mixes the two in one cell,
/// its water or its fat.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Pool {
    Whole,
    Water,
    Fat,
}

/// One drawn factor per tissue and quantity: `1 + cv z`, `z` clipped to two deviations.
fn factors(seed: u64, cv: [f64; 4]) -> (Vec<[f64; 4]>, [f64; N_STATE], [f64; N_STATE]) {
    let mut dr = Draws::new(seed, Block::Values);
    let (mut f, mut t1, mut t2) = (Vec::new(), [1.0; N_STATE], [1.0; N_STATE]);
    let (body, body_state) = (N_FIRST + N_BODY, N_FIRST_STATE + N_BODY_STATE);
    let (joint, joint_state) = (body + N_STRUCTURE, body_state + N_STRUCTURE_STATE);
    let (organ, late) = (joint + N_ORGAN, N_BEFORE_LATE_TISSUE);
    // Tissues and states added later draw later, so an earlier anatomy keeps its values.
    for (tissues, states) in [
        (0..N_FIRST, 0..N_FIRST_STATE),
        (N_FIRST..body, N_FIRST_STATE..body_state),
        (body..joint, body_state..joint_state),
        (joint..organ, joint_state..N_BEFORE_VASCULAR),
        (organ..N_BEFORE_TORSO, N_BEFORE_VASCULAR..N_BEFORE_VASCULAR),
        (0..0, N_BEFORE_VASCULAR..N_STATE_BEFORE_TORSO),
        (N_BEFORE_TORSO..late, N_STATE_BEFORE_TORSO..N_BEFORE_CHEST),
        (0..0, N_BEFORE_CHEST..N_BEFORE_LATE),
        (late..N_TISSUE, N_BEFORE_LATE..N_STATE),
    ] {
        f.extend(tissues.map(|_| -> [f64; 4] {
            std::array::from_fn(|q| 1.0 + cv[q] * dr.normal().clamp(-CLIP, CLIP))
        }));
        for i in states.clone() {
            t1[i] = dr.range(STATES[i].t1[0].0, STATES[i].t1[1].0);
        }
        for i in states {
            t2[i] = dr.range(STATES[i].t2[0].0, STATES[i].t2[1].0);
        }
    }
    (f, t1, t2)
}

pub fn table(seed: u64, c: &Course, pool: Pool) -> Vec<f32> {
    let (f, r1, r2) = factors(seed, c.cv);
    let of = if c.brain { relaxation } else { from_3t };
    let normal: Vec<_> = (0..N_TISSUE).map(|t| of(t, c.field_t)).collect();
    let mut out = Vec::with_capacity(N_STATE * N_TISSUE * COLS);
    for (i, state) in STATES.iter().enumerate() {
        for (tissue, base) in TISSUES.iter().enumerate() {
            let h = state.host.map_or(tissue, usize::from);
            let row = &TISSUES[h];
            let [V(mut t1, ..), V(mut t2, ..)] = normal[h];
            let [s1, s2, s_pd, s_adc] = c.scale[h];
            t1 *= f[h][0] * r1[i] * s1;
            t2 *= f[h][1] * r2[i] * s2;
            if i == usize::from(ACUTE) {
                t2 += row.acute_slope.0 * c.hours;
            }
            if c.agent && ENHANCING.contains(&(i as u8)) {
                t1 = 1000.0 / (1000.0 / t1 + AGENT_R1.0);
            }
            let mut pd = row.v[2].0 * f[h][2] * state.pd.0 * s_pd;
            let mut ppm = row.v[4].0;
            let mut adc = match c.no_adc {
                true => 0.0,
                false => row.v[3].0 * f[h][3] * state.adc.0 * 1e-3 * s_adc,
            };
            let fat = match i == usize::from(FATTY_LIVER) {
                true => c.fat_fraction.unwrap_or(0.0),
                false => 0.0,
            };
            // Each pool is a layer of a mean of two, hence the factor.
            match pool {
                Pool::Whole => {}
                Pool::Water => pd *= 2.0 * (1.0 - fat),
                Pool::Fat => {
                    pd *= 2.0 * fat;
                    if fat > 0.0 {
                        let own = usize::from(FAT);
                        (t1, t2) = (normal[own][0].0 * f[own][0], normal[own][1].0 * f[own][1]);
                        (adc, ppm) = (0.0, TISSUES[own].v[4].0);
                    }
                }
            }
            let label = if i == 0 { base.label } else { state.label };
            let lesion = f64::from(u8::from(i != 0));
            out.extend([t1, t2, pd, adc, ppm, f64::from(label), lesion].map(|v| v as f32));
        }
    }
    out
}

/// One listed value: `(tissue or state, field T, quantity, value, unit, status, reference)`.
pub type Listed = (
    &'static str,
    f64,
    &'static str,
    f64,
    &'static str,
    &'static str,
    &'static str,
);

/// The brain's T1 and T2 at `field`, and the lesion ratios, which are those of 3 T at every field.
pub fn listing_at(field: f64) -> Vec<Listed> {
    let mut out = Vec::new();
    for (i, t) in TISSUES.iter().enumerate() {
        if (1..=8).contains(&t.label) && t.label != BONE {
            for (v, q) in relaxation(i, field).into_iter().zip(["t1", "t2"]) {
                out.push((t.name, field, q, v.0, "ms", v.1.name(), v.2));
            }
        }
    }
    for (i, t) in TISSUES.iter().enumerate().filter(|(_, t)| t.label >= 14) {
        for (v, q) in from_3t(i, field).into_iter().zip(["t1", "t2"]) {
            out.push((t.name, field, q, v.0, "ms", v.1.name(), v.2));
        }
    }
    let ratios = listing()
        .into_iter()
        .filter(|r| r.4 == "ratio" && r.0 != "all");
    out.extend(ratios.map(|r| (r.0, field, r.2, r.3, r.4, Status::Assumption.name(), r.6)));
    out
}

pub fn listing() -> Vec<Listed> {
    let mut out = Vec::new();
    let mut add =
        |name, field, q, v: V, unit| out.push((name, field, q, v.0, unit, v.1.name(), v.2));
    for t in &TISSUES {
        let cells = [
            ("t1", "ms"),
            ("t2", "ms"),
            ("pd", "rel"),
            ("adc", "1e-3 mm^2/s"),
            ("ppm", "ppm"),
        ];
        for (v, (q, unit)) in t.v.iter().zip(cells) {
            add(t.name, 3.0, q, *v, unit);
        }
        if t.label <= 8 && t.label != 2 && t.label != 0 {
            let low = t.low.unwrap_or([
                V(t.v[0].0, Status::Assumption, ""),
                V(t.v[1].0, Status::Assumption, ""),
            ]);
            add(t.name, 1.5, "t1", low[0], "ms");
            add(t.name, 1.5, "t2", low[1], "ms");
            for (v, (q, unit)) in t.v.iter().zip(cells).skip(2) {
                add(t.name, 1.5, q, V(v.0, Status::Assumption, ""), unit);
            }
        }
        if t.acute_slope.0 > 0.0 {
            add(t.name, 3.0, "t2_acute_slope", t.acute_slope, "ms/h");
        }
    }
    for s in STATES.iter().skip(1) {
        if s.name != "stroke_acute" {
            add(s.name, 3.0, "t1_ratio_low", s.t1[0], "ratio");
            add(s.name, 3.0, "t1_ratio_high", s.t1[1], "ratio");
            add(s.name, 3.0, "t2_ratio_low", s.t2[0], "ratio");
            add(s.name, 3.0, "t2_ratio_high", s.t2[1], "ratio");
        }
        add(s.name, 3.0, "pd_ratio", s.pd, "ratio");
        add(s.name, 3.0, "adc_ratio", s.adc, "ratio");
    }
    add("tumour_rim", 3.0, "agent_delta_r1", AGENT_R1, "1/s");
    add("all", 3.0, "coefficient_of_variation", CV, "ratio");
    out
}
