//! The between-patient spread a spec may ask for, refused when a draw could leave the tissue
//! non-physical.

use super::late::ENHANCING;
use super::refuse;
use super::relaxation::{from_3t, relaxation};
use super::shape::{ROW, Scene, painted_over};
use super::states::{ACUTE, AGENT_R1, CV, STATES};
use super::tissue::{N_TISSUE, TISSUES, V};
use super::values::{CLIP, Course};
use crate::core::error::Result;

/// The `t1, t2, pd, adc` coefficients of variation of `asked`. Below `1 / CLIP` no drawn value
/// can reach zero.
pub(super) fn check(asked: Option<[f64; 4]>) -> Result<[f64; 4]> {
    let cv = asked.unwrap_or([CV.0; 4]);
    if cv.iter().any(|v| !(0.0..1.0 / CLIP).contains(v)) {
        return refuse(format!(
            "tissue_cv must be at least 0 and below {}, or a value can reach zero; got {cv:?}",
            1.0 / CLIP
        ));
    }
    Ok(cv)
}

/// Refuse a spread under which some draw would put T2 above T1 in a tissue or lesion of `scene`.
/// Where the table's own values already do (blood at the lowest fields), nothing is refused.
pub(super) fn physical(scene: &Scene, c: &Course) -> Result<()> {
    let rows = scene.rows.as_chunks::<ROW>().0;
    let painted = rows
        .iter()
        .filter(|r| r[0] >= 0.0)
        .fold(0u64, |m, r| m | 1 << r[0] as u64);
    let mut states = vec![(0usize, painted)];
    states.extend(
        rows.iter()
            .filter(|r| r[1] > 0.0)
            .map(|r| (r[1] as usize, painted & painted_over(r))),
    );
    let of = if c.brain { relaxation } else { from_3t };
    for (i, tissues) in states {
        let state = &STATES[i];
        for tissue in (0..N_TISSUE).filter(|t| tissues & 1 << t != 0) {
            let h = state.host.map_or(tissue, usize::from);
            if TISSUES[h].v[2].0 == 0.0 {
                continue;
            }
            let [V(t1, ..), V(t2, ..)] = of(h, c.field_t);
            let (t1, t2) = (t1 * c.scale[h][0], t2 * c.scale[h][1]);
            let at = |cv1: f64, cv2: f64| {
                let mut low = t1 * (1.0 - CLIP * cv1) * state.t1[0].0;
                let mut high = t2 * (1.0 + CLIP * cv2) * state.t2[1].0;
                if i == usize::from(ACUTE) {
                    high += TISSUES[h].acute_slope.0 * c.hours;
                }
                if c.agent && ENHANCING.contains(&(i as u8)) {
                    low = 1000.0 / (1000.0 / low + AGENT_R1.0);
                }
                (low, high)
            };
            let (nominal1, nominal2) = at(0.0, 0.0);
            let (low, high) = at(c.cv[0], c.cv[1]);
            let own = [t1 / c.scale[h][0], t2 / c.scale[h][1]];
            if (nominal2 <= nominal1 || own[1] <= own[0]) && high > low {
                let name = if i == 0 { TISSUES[h].name } else { state.name };
                return refuse(format!(
                    "tissue_cv {:?} of t1 and t2, or tissue_scale, allows T2 ({high:.0} ms) above T1 ({low:.0} ms) \
                     in {name} at {} T",
                    &c.cv[..2],
                    c.field_t
                ));
            }
        }
    }
    Ok(())
}
