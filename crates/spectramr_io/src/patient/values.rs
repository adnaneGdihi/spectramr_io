//! A patient's material table: one row per (lesion state, tissue) of `t1_ms, t2_ms, pd,
//! adc mm^2/s, ppm, label, lesion`, and the flat listing of the values behind it.

use super::draw::{Block, Draws};
use super::relaxation::{knee, relaxation};
use super::tissue::*;

/// float32 per material.
pub const COLS: usize = 7;

pub struct Course {
    /// Hours since onset (acute stroke only).
    pub hours: f64,
    pub agent: bool,
    pub field_t: f64,
    pub knee: bool,
    /// A knee without `knee_adc` has no ADC map.
    pub no_adc: bool,
}

/// One drawn factor per tissue and quantity: `1 + CV z`, `z` clipped to two deviations.
fn factors(seed: u64) -> (Vec<[f64; 4]>, [f64; N_STATE], [f64; N_STATE]) {
    let mut dr = Draws::new(seed, Block::Values);
    let f = (0..N_TISSUE)
        .map(|_| std::array::from_fn(|_| 1.0 + CV.0 * dr.normal().clamp(-2.0, 2.0)))
        .collect();
    let t1 = std::array::from_fn(|i| dr.range(STATES[i].t1[0].0, STATES[i].t1[1].0));
    let t2 = std::array::from_fn(|i| dr.range(STATES[i].t2[0].0, STATES[i].t2[1].0));
    (f, t1, t2)
}

pub fn table(seed: u64, c: &Course) -> Vec<f32> {
    let (f, r1, r2) = factors(seed);
    let of = if c.knee { knee } else { relaxation };
    let normal: Vec<_> = (0..N_TISSUE).map(|t| of(t, c.field_t)).collect();
    let mut out = Vec::with_capacity(N_STATE * N_TISSUE * COLS);
    for (i, state) in STATES.iter().enumerate() {
        for (tissue, base) in TISSUES.iter().enumerate() {
            let h = state.host.map_or(tissue, usize::from);
            let row = &TISSUES[h];
            let [V(mut t1, ..), V(mut t2, ..)] = normal[h];
            t1 *= f[h][0] * r1[i];
            t2 *= f[h][1] * r2[i];
            if i == usize::from(ACUTE) {
                t2 += row.acute_slope.0 * c.hours;
            }
            if i == usize::from(RIM) && c.agent {
                t1 = 1000.0 / (1000.0 / t1 + AGENT_R1.0);
            }
            let pd = row.v[2].0 * f[h][2] * state.pd.0;
            let adc = match c.no_adc {
                true => 0.0,
                false => row.v[3].0 * f[h][3] * state.adc.0 * 1e-3,
            };
            let label = if i == 0 { base.label } else { state.label };
            let lesion = f64::from(u8::from(i != 0));
            out.extend([t1, t2, pd, adc, row.v[4].0, f64::from(label), lesion].map(|v| v as f32));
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
        for (v, q) in knee(i, field).into_iter().zip(["t1", "t2"]) {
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
