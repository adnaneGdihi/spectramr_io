//! The played sequence, one entry per excitation and per ADC. k starts at 0 at the RF centre of
//! the excitation and changes sign at the RF centre of a refocusing pulse; b is
//! `4 pi^2 int |k|^2 dt` from excitation to echo over all gradients played (labels and
//! definitions are never used). Times are integer picoseconds from the excitation block's start,
//! so identical repetitions give identical bits.

use super::events::RfUse;
use super::lines::bad;
use super::parse::Sequence;
use super::played::{Pulse, axis_pieces, events, ps, sec};
use super::walk::walk;
use crate::core::error::Result;
use std::collections::BTreeMap;

#[derive(Clone, Debug)]
pub struct Excitation {
    pub t_s: f64,
    /// Excitation to first refocusing centre.
    pub tau_s: Option<f64>,
    pub tr_s: f64,
    pub flip_deg: f64,
    pub refocus_deg: f64,
    pub n_refocus: usize,
    pub n_other_rf: usize,
    pub n_adc: usize,
    /// `|k|` at the first refocusing centre, before the sign change (cycles/m).
    pub crusher_m: f64,
    /// Moment from the last ADC sample to the next excitation block (cycles/m).
    pub spoiler_m: f64,
}

#[derive(Clone, Debug)]
pub struct AdcEvent {
    pub excitation: usize,
    pub te_s: f64,
    /// Sample times from the excitation centre.
    pub t_s: Vec<f64>,
    pub k: Vec<[f64; 3]>,
    /// s/mm^2 at the echo.
    pub b: f64,
    pub b_tensor: [[f64; 3]; 3],
    pub dwell_s: f64,
    pub labels: BTreeMap<String, i64>,
}

#[derive(Debug, Default)]
pub struct Timeline {
    pub excitations: Vec<Excitation>,
    pub adcs: Vec<AdcEvent>,
}

struct Sampled {
    block: usize,
    times: Vec<i64>,
    dwell_s: f64,
}

fn norm(v: [f64; 3]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

pub fn timeline(s: &Sequence) -> Result<Timeline> {
    let e = events(s)?;
    let exc: Vec<usize> = (0..e.pulses.len())
        .filter(|&i| e.pulses[i].use_ == RfUse::Excitation)
        .collect();
    let mut adcs = Vec::new();
    let mut labels = BTreeMap::new();
    let mut block_labels = Vec::with_capacity(s.blocks.len());
    for (i, b) in s.blocks.iter().enumerate() {
        s.ext
            .apply(b.ext, &mut labels)
            .map_err(|m| bad(b.line, m))?;
        if b.adc != 0 {
            let a = &s.adc[&b.adc];
            let times = (0..a.n)
                .map(|n| ps(a.delay_s + a.dwell_s * (n as f64 + 0.5)))
                .collect();
            adcs.push(Sampled {
                block: i,
                times,
                dwell_s: a.dwell_s,
            });
        }
        block_labels.push(labels.clone());
    }
    if let Some(first) = adcs.first()
        && exc.first().is_none_or(|&i| e.pulses[i].block > first.block)
    {
        return Err(bad(
            s.blocks[first.block].line,
            "an ADC precedes the first excitation",
        ));
    }

    let mut out = Timeline::default();
    let mut next_adc = 0;
    for (n, &p) in exc.iter().enumerate() {
        let pulse = &e.pulses[p];
        let first = pulse.block;
        let origin = e.start[first];
        let t_exc = pulse.center;
        let next = exc.get(n + 1).map(|&q| &e.pulses[q]);
        let t_end = next.map_or(e.start[s.blocks.len()] - origin, |q| {
            e.start[q.block] - origin + q.center
        });
        let last = next.map_or(s.blocks.len(), |q| q.block + 1);
        let others: Vec<(&Pulse, i64)> = e
            .pulses
            .iter()
            .map(|r| (r, e.start[r.block] - origin + r.center))
            .filter(|(_, t)| *t > t_exc && *t < t_end)
            .collect();
        let refocus: Vec<(f64, i64)> = others
            .iter()
            .filter(|(r, _)| r.use_ == RfUse::Refocusing)
            .map(|(r, t)| (r.flip_deg, *t))
            .collect();
        let echo = refocus.first().map(|&(_, t)| 2 * t - t_exc);
        let mine_from = next_adc;
        let mut mine: Vec<(usize, Vec<i64>)> = Vec::new();
        while next_adc < adcs.len() && adcs[next_adc].block < last {
            let a = &adcs[next_adc];
            let at = e.start[a.block] - origin;
            let times: Vec<i64> = a.times.iter().map(|t| at + t).collect();
            if times[0] > t_end {
                break;
            }
            if times[0] <= t_exc || times[times.len() - 1] >= t_end {
                return Err(bad(
                    s.blocks[a.block].line,
                    "an ADC straddles an excitation",
                ));
            }
            mine.push((next_adc, times));
            next_adc += 1;
        }
        debug_assert_eq!(mine.len(), next_adc - mine_from);
        let next_block_start = next.map_or(t_end, |q| e.start[q.block] - origin);

        let axes: [Vec<_>; 3] = std::array::from_fn(|a| axis_pieces(&e, first..last, origin, a));
        let mut points = vec![t_exc, t_end, next_block_start];
        points.extend(axes.iter().flatten().flat_map(|p| [p.0, p.1]));
        points.extend(refocus.iter().map(|r| r.1));
        points.extend(echo);
        for (i, times) in &mine {
            points.extend_from_slice(times);
            points.push(times[times.len() - 1] + ps(0.5 * adcs[*i].dwell_s));
        }
        points.retain(|&t| t >= t_exc && t <= t_end);
        points.sort_unstable();
        points.dedup();
        let flips: Vec<i64> = refocus.iter().map(|r| r.1).collect();
        let w = walk(&points, &axes, &flips);
        let index = |t: i64| points.partition_point(|&x| x < t).min(points.len() - 1);

        let spoiler_m = mine.last().map_or(0.0, |(i, times)| {
            let end = w.k[index(times[times.len() - 1] + ps(0.5 * adcs[*i].dwell_s))];
            let k = w.k[index(next_block_start.max(times[times.len() - 1]))];
            norm(std::array::from_fn(|a| k[a] - end[a]))
        });
        for (i, times) in &mine {
            let at: Vec<usize> = times.iter().map(|&t| index(t)).collect();
            let echo = echo.unwrap_or_else(|| {
                let m = (0..at.len())
                    .min_by(|&x, &y| norm(w.k[at[x]]).total_cmp(&norm(w.k[at[y]])))
                    .unwrap_or(0);
                times[m]
            });
            if echo > t_end {
                return Err(bad(
                    s.blocks[adcs[*i].block].line,
                    "the echo falls after the next excitation",
                ));
            }
            let tensor = w.b[index(echo)];
            out.adcs.push(AdcEvent {
                excitation: n,
                te_s: sec(echo - t_exc),
                t_s: times.iter().map(|&t| sec(t - t_exc)).collect(),
                k: at.iter().map(|&j| w.k[j]).collect(),
                b: tensor[0][0] + tensor[1][1] + tensor[2][2],
                b_tensor: tensor,
                dwell_s: adcs[*i].dwell_s,
                labels: block_labels[adcs[*i].block].clone(),
            });
        }
        out.excitations.push(Excitation {
            t_s: sec(origin + t_exc),
            tau_s: refocus.first().map(|&(_, t)| sec(t - t_exc)),
            // The last repetition ends with the file: its length counts from its own block.
            tr_s: sec(if next.is_some() { t_end - t_exc } else { t_end }),
            flip_deg: pulse.flip_deg,
            refocus_deg: refocus.first().map_or(0.0, |r| r.0),
            n_refocus: refocus.len(),
            n_other_rf: others.len() - refocus.len(),
            n_adc: mine.len(),
            crusher_m: w.before_flip.map_or(0.0, norm),
            spoiler_m,
        });
    }
    if next_adc != adcs.len() {
        return Err(bad(
            s.blocks[adcs[next_adc].block].line,
            "an ADC lies outside every repetition",
        ));
    }
    Ok(out)
}
