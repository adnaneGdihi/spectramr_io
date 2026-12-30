//! The spin-echo family writer: slice-selective RF, crushers on z around the refocusing pulse, a
//! spoiler on z, an optional diffusion pair on one axis (one lobe each side of the refocusing
//! pulse, before the readout prephaser and phase encode, so they have no cross term), and the
//! k = 0 sample (index nx/2) on TE. The lobe amplitude is solved from the computed b.

use super::design::{RASTER_US, TBW, Trap, up};
use super::emit::{Block, render};
use super::parse::read;
use super::protocol::{SpinEchoProtocol, refuse, whole};
use super::timeline::timeline;
use crate::core::error::Result;
use std::collections::BTreeMap;
use std::sync::{Mutex, PoisonError};

/// Solved lobes by protocol: the scans of one protocol differ in their lines only.
static LOBES: Mutex<BTreeMap<String, f64>> = Mutex::new(BTreeMap::new());
/// Lobes kept before the store starts over.
const MAX_LOBES: usize = 256;

impl SpinEchoProtocol {
    /// The blocks of one repetition; `lobe` is the diffusion amplitude in Hz/m.
    fn repetition(&self, line: usize, sampled: bool, lobe: Option<f64>) -> Result<Vec<Block>> {
        let l = self.limits();
        let (ny, nx) = self.matrix;
        let te = whole("te_ms", self.te_ms * 1e3, 2 * RASTER_US)?;
        let tr = whole("tr_ms", self.tr_ms * 1e3, RASTER_US)?;
        let slice = self.slice_mm * 1e-3;
        let rf_us = self.rf_us()?;
        let dwell_ns = whole("dwell_us (in ns)", self.dwell_us * 1e3, 100)?;
        let dwell = dwell_ns as f64 * 1e-3;
        let echo_offset = dwell * (nx + 1) as f64 / 2.0;
        if (echo_offset - echo_offset.round()).abs() > 1e-6 {
            return Err(refuse(format!(
                "dwell_us * (nx + 1) / 2 must be a whole number of microseconds, got {echo_offset}"
            )));
        }
        let g_ss = TBW / (rf_us as f64 * 1e-6 * slice);
        let g_ro = 1.0 / (self.fov_mm.1 * 1e-3 * dwell * 1e-6);
        for (name, g, longer) in [
            ("slice-select", g_ss, "pulse_ms or the slice"),
            ("readout", g_ro, "dwell_us or the field of view"),
        ] {
            if g > l.grad {
                return Err(refuse(format!(
                    "the {name} gradient ({g:.0} Hz/m) exceeds max_grad_mt_m; lengthen {longer}"
                )));
            }
        }
        let ss = Trap {
            amp: g_ss,
            rise: l.rise_us(g_ss),
            flat: rf_us,
        };
        // Moment from the pulse centre to the end of the slice-select gradient.
        let half = g_ss * (rf_us as f64 / 2.0 + ss.rise as f64 / 2.0) * 1e-6;
        let rephase = Trap::of_area(-half, l);
        let crush_area = (4.0 / slice).max(2000.0);
        let crush = Trap::of_area(crush_area, l);
        let spoil = Trap::of_area(2.0 * crush_area, l);
        // The echo sample sits `echo_offset` after the ADC starts.
        let t_exc = ss.rise + rf_us / 2;
        let t_echo = t_exc + te;
        let echo_offset = echo_offset.round() as i64;
        let ro_rise = l.rise_us(g_ro);
        let ro_start = (t_echo - echo_offset - ro_rise).div_euclid(RASTER_US) * RASTER_US;
        let delay = t_echo - echo_offset - ro_start;
        let span = nx as f64 * dwell;
        let ro = Trap {
            amp: g_ro,
            rise: ro_rise,
            flat: up((delay - ro_rise) as f64 + span),
        };
        let pre_area =
            -g_ro * (ro_rise as f64 / 2.0 + (delay + echo_offset - ro_rise) as f64) * 1e-6;
        let fy = self.fov_mm.0 * 1e-3;
        let widest = pre_area.abs().max(ny as f64 / 2.0 / fy);
        let pre = Trap::of_area(widest, l);
        let pre_start = ro_start - pre.dur();

        let first_end = t_exc + rf_us / 2 + ss.rise + rephase.dur();
        let ref_start = te / 2;
        let ref_end = ref_start + 2 * ss.rise + rf_us;
        let slack = (ref_start - crush.dur() - first_end).min(pre_start - ref_end - crush.dur());
        if slack < 0 {
            // Both gaps grow by half of what the echo time does.
            let least = te + 2 * RASTER_US * ((-slack + RASTER_US - 1) / RASTER_US);
            return Err(refuse(format!(
                "te_ms {} is too short for this matrix, dwell and slice, which take {}; \
                 a shorter dwell_us takes less",
                self.te_ms,
                least as f64 * 1e-3
            )));
        }
        let d = slack / RASTER_US * RASTER_US;

        let g = |axis: usize, t: Trap| {
            let mut a = [None; 3];
            a[axis] = Some(t);
            a
        };
        let play = |t: Trap, grad: [Option<Trap>; 3]| Block {
            dur: t.dur(),
            grad,
            ..Default::default()
        };
        let wait = |dur: i64| Block {
            dur,
            ..Default::default()
        };
        let pulse = |flip: f64, refocus: bool| Block {
            dur: 2 * ss.rise + rf_us,
            rf: Some((flip, ss.rise, refocus)),
            grad: g(2, ss),
            ..Default::default()
        };
        let pair = lobe.map(|amp| {
            let rise = l.rise_us(l.grad);
            let t = Trap {
                amp,
                rise,
                flat: d - 2 * rise,
            };
            (t, g(self.b_axis as usize, t))
        });
        if let Some((t, _)) = pair
            && t.flat < 0
        {
            return Err(refuse(format!(
                "te_ms {} leaves no room for a diffusion lobe at max_grad_mt_m {}",
                self.te_ms, self.max_grad_mt_m
            )));
        }
        let lobe_dur = pair.map_or(0, |(t, _)| t.dur());

        let mut out = vec![pulse(90.0, false), play(rephase, g(2, rephase))];
        if let Some((t, grad)) = pair {
            out.push(play(t, grad));
        }
        out.push(wait(ref_start - crush.dur() - first_end - lobe_dur));
        out.push(play(crush, g(2, crush)));
        out.push(pulse(180.0, true));
        out.push(play(crush, g(2, crush)));
        out.push(wait(pre_start - ref_end - crush.dur() - lobe_dur));
        if let Some((t, grad)) = pair {
            out.push(play(t, grad));
        }
        let pe = (line as f64 - (ny / 2) as f64) / fy;
        out.push(play(
            pre,
            [Some(pre.with_area(pre_area)), Some(pre.with_area(pe)), None],
        ));
        out.push(Block {
            dur: ro.dur(),
            rf: None,
            grad: g(0, ro),
            adc: sampled.then_some((nx, dwell_ns, delay)),
        });
        out.push(play(spoil, g(2, spoil)));
        let used: i64 = out.iter().map(|b| b.dur).sum();
        if used > tr {
            return Err(refuse(format!(
                "tr_ms {} is shorter than one repetition ({used} us)",
                self.tr_ms
            )));
        }
        out.push(wait(tr - used));
        out.retain(|b| b.dur > 0);
        Ok(out)
    }

    fn render_lines(&self, lines: &[usize], dummies: usize, lobe: Option<f64>) -> Result<String> {
        let mut blocks = Vec::new();
        for _ in 0..dummies {
            blocks.extend(self.repetition(self.matrix.0 / 2, false, lobe)?);
        }
        for &line in lines {
            blocks.extend(self.repetition(line, true, lobe)?);
        }
        Ok(render(&blocks, self.fov_mm, self.slice_mm, self.rf_us()?))
    }

    /// The computed b of the k = 0 line with lobes of amplitude `amp`.
    fn b_of(&self, amp: f64) -> Result<f64> {
        let text = self.render_lines(&[self.matrix.0 / 2], 0, Some(amp))?;
        Ok(timeline(&read(text.as_bytes())?)?.adcs[0].b)
    }

    /// [`Self::solve`], once per protocol. The lobe depends on neither the lines nor the dummies.
    fn lobe(&self) -> Result<f64> {
        let key = format!(
            "{:?}",
            SpinEchoProtocol {
                lines: Vec::new(),
                dummies: 0,
                ..self.clone()
            }
        );
        let kept = || LOBES.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(&amp) = kept().get(&key) {
            return Ok(amp);
        }
        let amp = self.solve()?;
        let mut rows = kept();
        if rows.len() >= MAX_LOBES {
            rows.clear();
        }
        rows.insert(key, amp);
        Ok(amp)
    }

    /// The lobe amplitude whose computed b is `b_value`: b is a quadratic in the amplitude.
    fn solve(&self) -> Result<f64> {
        let h = self.limits().grad / 2.0;
        let (f0, f1, f2) = (self.b_of(0.0)?, self.b_of(h)?, self.b_of(2.0 * h)?);
        if f2 < self.b_value * 0.995 {
            return Err(refuse(format!(
                "te_ms {} and max_grad_mt_m {} hold b = {f2:.1} s/mm^2 at most, not {}",
                self.te_ms, self.max_grad_mt_m, self.b_value
            )));
        }
        let c2 = (f2 - 2.0 * f1 + f0) / (2.0 * h * h);
        let c1 = (f1 - f0) / h - c2 * h;
        let disc = (c1 * c1 - 4.0 * c2 * (f0 - self.b_value)).max(0.0);
        let amp = ((-c1 + disc.sqrt()) / (2.0 * c2)).clamp(0.0, 2.0 * h);
        let got = self.b_of(amp)?;
        if (got - self.b_value).abs() > 0.005 * self.b_value {
            return Err(refuse(format!(
                "b = {} s/mm^2 cannot be reached; the closest computed b is {got:.3}",
                self.b_value
            )));
        }
        Ok(amp)
    }
}

/// The text of a signed 1.5.0 `.seq` file playing `p`.
pub fn write_spin_echo(p: &SpinEchoProtocol) -> Result<String> {
    p.check()?;
    let lobe = if p.b_value > 0.0 {
        Some(p.lobe()?)
    } else {
        None
    };
    p.render_lines(&p.lines, p.dummies, lobe)
}
