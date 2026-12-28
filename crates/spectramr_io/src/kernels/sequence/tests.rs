use super::*;
use crate::kernels::epg::{Epg, FseTrain};
use crate::kernels::scanner_twin::{self as twin, Method};
use crate::pulseq::{
    GAMMA_HZ_PER_T, Period, Readout, Segment, program, read, timeline, write_spin_echo,
};
use std::f64::consts::TAU;

pub(super) const SLICE: f64 = 5e-3;

pub(super) fn grid(n: usize) -> Grid {
    Grid {
        cells: (n, n),
        matrix: (n, n),
        fov_mm: (224.0, 224.0),
        slice_mm: SLICE * 1e3,
        field_t: 3.0,
        offset_mm: 0.0,
        concomitant: None,
        mirror_mm: 0.0,
    }
}

/// A small deterministic generator, uniform in [0, 1).
pub(super) struct Lcg(pub u64);
impl Lcg {
    pub fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

pub(super) struct Maps([Vec<f32>; 7]);
impl Maps {
    pub fn uniform(n: usize, v: [f32; 7]) -> Self {
        Maps(v.map(|v| vec![v; n * n]))
    }
    pub fn object(&self) -> Object<'_> {
        let m = &self.0;
        Object {
            t1_ms: &m[0],
            t2_ms: &m[1],
            pd: &m[2],
            adc: &m[3],
            ppm: &m[4],
            b0_hz: &m[5],
            b1: &m[6],
            spread: None,
            tensor: None,
        }
    }
}

/// A period of `dt` with a constant z gradient of moment `qz` and an optional readout.
pub(super) fn period(flip: f64, phase: f64, dt: f64, qz: f64, readout: Option<usize>) -> Period {
    Period {
        excitation: 0,
        flip_deg: flip,
        phase_rad: phase,
        dt_s: dt,
        spoiled: false,
        q: [0.0, 0.0, qz],
        m1: [0.0, 0.0, 0.5 * qz * dt],
        b: 4e-6 * std::f64::consts::PI.powi(2) * qz * qz * dt / 3.0,
        bt: [0.0; 6],
        nodes: vec![],
        readouts: readout.map_or(0..0, |i| i..i + 1),
    }
}

pub(super) fn readout(i: usize, p: &Period, at: f64, n: usize, dwell: f64) -> Readout {
    let t: Vec<f64> = (0..n)
        .map(|j| at + (j as f64 - (n / 2) as f64) * dwell)
        .collect();
    let mid = t[n / 2];
    let q = |t: f64| [0.0, 0.0, p.q[2] * t / p.dt_s];
    Readout {
        period: i,
        dwell_s: dwell,
        phase_rad: 0.0,
        q: t.iter().map(|&t| q(t)).collect(),
        m1: [0.0, 0.0, 0.5 * q(mid)[2] * mid],
        b: p.b * (mid / p.dt_s).powi(3),
        bt: [0.0; 6],
        segments: vec![Segment {
            first: 0,
            end: n,
            nodes: 0,
            mid_s: 0.5 * (t[0] + t[n - 1]),
            grad: [0.0; 3],
        }],
        t_s: t,
    }
}

/// Every spin on its own: rotations of (Mx, My, Mz) and precession, averaged over the slice.
fn isochromats(p: &Program, t1: f64, t2: f64, f: f64, b1: f64, spins: usize) -> Vec<C64> {
    let mut out = vec![C64::default(); p.samples()];
    for s in 0..spins {
        let z = ((s as f64 + 0.5) / spins as f64 - 0.5) * SLICE;
        let mut m = [0.0f64, 0.0, 1.0];
        let mut at = 0;
        for period in &p.periods {
            // Rodrigues' formula about (cos p, sin p, 0). The transverse phase runs as
            // exp(-2 pi i (...)), so positive flips turn z towards -i exp(i p).
            let (sin, cos) = (period.flip_deg * b1).to_radians().sin_cos();
            let u = [period.phase_rad.cos(), period.phase_rad.sin(), 0.0];
            let dot = u[0] * m[0] + u[1] * m[1];
            let cross = [u[1] * m[2], -u[0] * m[2], u[0] * m[1] - u[1] * m[0]];
            m = std::array::from_fn(|a| m[a] * cos + cross[a] * sin + u[a] * dot * (1.0 - cos));
            let free = |t: f64, q: f64| {
                C64::new(m[0], m[1]) * C64::from_polar((-t / t2).exp(), -TAU * (f * t + q * z))
            };
            for r in &p.readouts[period.readouts.clone()] {
                for (t, q) in r.t_s.iter().zip(&r.q) {
                    out[at] += free(*t, q[2]) * C64::new(0.0, 1.0) / spins as f64;
                    at += 1;
                }
            }
            let xy = free(period.dt_s, period.q[2]);
            m = [xy.re, xy.im, 1.0 + (m[2] - 1.0) * (-period.dt_s / t1).exp()];
        }
    }
    out
}

/// The signal of a uniform object's centre of k-space is that of one cell.
fn engine(p: &Program, v: [f32; 7], t2p: Option<f32>, min: f64) -> Vec<C64> {
    let g = grid(2);
    let maps = Maps::uniform(2, v);
    let graph = graph(p, &g, min).unwrap();
    let coils = vec![C32::new(1.0, 0.0); 4];
    let t2p = t2p.map(|v| vec![v; 4]);
    let out = play(p, &graph, &g, &maps.object(), t2p.as_deref(), &coils, 1).unwrap();
    // 2 x 2 cells at the orthonormal scale 1/2.
    out.iter()
        .map(|v| C64::new(v.re.into(), v.im.into()) / 2.0)
        .collect()
}

pub(super) fn assert_close(a: &[C64], b: &[C64], tol: f64) {
    assert_eq!(a.len(), b.len());
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert!((a - b).norm() < tol, "sample {i}: {a} against {b}");
    }
}

#[test]
fn random_programs_match_single_spins() {
    let mut rng = Lcg(7);
    for case in 0..12 {
        let mut p = Program::default();
        for i in 0..7 {
            let dt = 0.004 + 0.02 * rng.next();
            // Moments of any size: whole and fractional turns across the slice.
            let qz = (rng.next() - 0.4) * 3.0 / SLICE;
            let q = period(160.0 * rng.next() + 5.0, TAU * rng.next(), dt, qz, Some(i));
            p.readouts.push(readout(i, &q, 0.5 * dt, 5, 2e-4));
            p.periods.push(q);
        }
        let (t1, t2, f, b1) = (
            0.3 + rng.next(),
            0.03 + 0.1 * rng.next(),
            60.0 * (rng.next() - 0.5),
            0.8 + 0.4 * rng.next(),
        );
        let v = [
            t1 as f32 * 1e3,
            t2 as f32 * 1e3,
            1.0,
            0.0,
            0.0,
            f as f32,
            b1 as f32,
        ];
        let got = engine(&p, v, None, 0.0);
        let want = isochromats(&p, t1, t2, f, b1, 4000);
        assert!(
            want.iter().map(|v| v.norm()).fold(0.0, f64::max) > 0.05,
            "case {case} is empty"
        );
        assert_close(&got, &want, 2e-5);
    }
}

#[test]
fn an_echo_train_matches_the_epg_kernel() {
    let (etl, esp) = (12, 0.01);
    let crush = 4.0 / SLICE;
    let mut p = Program::default();
    p.periods.push(period(90.0, 0.0, esp / 2.0, crush, None));
    for i in 0..etl {
        let q = period(130.0, TAU / 4.0, esp, 2.0 * crush, Some(i));
        let mut r = readout(i, &q, esp / 2.0, 1, 1e-5);
        r.period = i + 1;
        p.readouts.push(r);
        p.periods.push(q);
    }
    let (t1, t2, b1) = (900.0, 90.0, 0.93);
    let got = engine(&p, [t1, t2, 1.0, 0.0, 0.0, 0.0, b1], None, 0.0);
    let mut want = vec![0f32; etl];
    let train = FseTrain::new(90.0, 130.0, etl, esp * 1e3);
    Epg::new(train).unwrap().echoes(1.0, t1, t2, b1, &mut want);
    for (g, w) in got.iter().zip(&want) {
        assert!(
            (g.norm() - f64::from(w.abs())).abs() < 3e-6,
            "{g} against {w}"
        );
    }
}

#[test]
fn reversible_dephasing_refocuses_at_the_echo_only() {
    let mut p = Program::default();
    p.periods.push(period(90.0, 0.0, 0.02, 0.0, None));
    let q = period(180.0, TAU / 4.0, 0.04, 0.0, Some(0));
    p.readouts.push(readout(1, &q, 0.02, 41, 5e-4));
    p.periods.push(q);
    let v = [1000.0, 80.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let (with, without) = (engine(&p, v, Some(30.0), 0.0), engine(&p, v, None, 0.0));
    for (n, (a, b)) in with.iter().zip(&without).enumerate() {
        let tau = (n as f64 - 20.0) * 5e-4;
        assert!(
            (a.norm() / b.norm() - (-tau.abs() / 0.03).exp()).abs() < 2e-5,
            "{n}"
        );
    }
}

#[test]
fn a_stimulated_echo_is_weighted_by_its_own_diffusion_time() {
    // 90 - tau - 90 - TM - 90 - tau: the echo at k = 0 has b = 4 pi^2 q^2 (TM + 2 tau / 3).
    let (tau, tm, turns) = (0.01, 0.2, 40.0);
    let mut p = Program::default();
    p.periods.push(period(90.0, 0.0, tau, turns / SLICE, None));
    p.periods
        .push(period(90.0, 0.0, tm, 11.0 * turns / SLICE, None));
    let q = period(90.0, 0.0, 2.0 * tau, 2.0 * turns / SLICE, Some(0));
    p.readouts.push(readout(2, &q, tau, 1, 1e-5));
    p.periods.push(q);
    let v = |d: f32| [1000.0, 100.0, 1.0, d, 0.0, 0.0, 1.0];
    let ratio = engine(&p, v(1e-3), None, 0.0)[0].norm() / engine(&p, v(0.0), None, 0.0)[0].norm();
    let q = TAU * turns / SLICE;
    let b = q * q * (tm + 2.0 * tau / 3.0) * 1e-6;
    assert!(
        b > 100.0 && (ratio.ln() + b * 1e-3).abs() < 1e-3,
        "{ratio} {b}"
    );
}

fn spin_echo(n: usize) -> crate::pulseq::Sequence {
    let mut q = crate::pulseq::tests::protocol(n, 0.0);
    q.dummies = 1;
    read(write_spin_echo(&q).unwrap().as_bytes()).unwrap()
}

/// The largest difference of a play of `s` from the closed form, over the largest sample.
fn off_closed_form(
    s: &crate::pulseq::Sequence,
    p: &Program,
    graph: &Graph,
    g: &Grid,
    maps: &Maps,
) -> f32 {
    let geometry = twin::Geometry {
        cells: g.cells,
        fov_mm: g.fov_mm,
        slice_mm: g.slice_mm,
        field_t: 3.0,
        adc_known: false,
        snr0: 1.0,
        noise_crossover_t: 0.0,
        defined_fov_m: None,
    };
    let plan = twin::plan(&timeline(s).unwrap(), geometry).unwrap();
    let coils = twin::coil_maps(&plan, 3, Some(1), true, 1).unwrap();
    let want = twin::simulate(&plan, &maps.object(), &coils, Method::Direct, 1)
        .unwrap()
        .kspace;
    let got = play(p, graph, g, &maps.object(), None, &coils, 2).unwrap();
    assert_eq!(got.len(), want.len());
    // The file states no RF phases, so the echo is the closed form up to one constant phase.
    let dot: C64 = got
        .iter()
        .zip(&want)
        .map(|(a, b)| {
            let v = a.conj() * b;
            C64::new(v.re.into(), v.im.into())
        })
        .sum();
    let turn = dot / dot.norm();
    let turn = C32::new(turn.re as f32, turn.im as f32);
    let peak = want.iter().map(|v| v.norm()).fold(0.0, f32::max);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a * turn - b).norm())
        .fold(0.0, f32::max);
    worst / peak
}

/// A TR far below the T2 of fluid, whose echoes of earlier excitations need more states than fit.
#[test]
fn a_perfectly_spoiled_short_tr_needs_few_states_and_plays_the_closed_form() {
    let n = 16;
    let mut q = crate::pulseq::tests::protocol(n, 0.0);
    (q.tr_ms, q.te_ms, q.dummies) = (200.0, 20.0, 24);
    let mut s = read(write_spin_echo(&q).unwrap().as_bytes()).unwrap();
    let g = grid(n);
    let refused = graph(&program(&s, 3.0).unwrap(), &g, 1e-4).unwrap_err();
    assert!(refused.to_string().contains("ideal_spoiling"), "{refused}");
    s.ideal_spoiling = true;
    let p = program(&s, 3.0).unwrap();
    let spoiled = |i: &usize| p.periods[*i].spoiled;
    assert!((0..p.periods.len() - 1).all(|i| spoiled(&i) == (i % 2 == 1)));
    let graph = graph(&p, &g, 1e-6).unwrap();
    assert!(graph.states < 400, "{}", graph.states);
    let maps = Maps::uniform(n, [4500.0, 2200.0, 1.0, 0.0, 0.0, 20.0, 1.0]);
    let worst = off_closed_form(&s, &p, &graph, &g, &maps);
    assert!(worst < 1e-3, "{worst}");
}

#[test]
fn a_played_spin_echo_file_matches_the_closed_form() {
    let n = 16;
    let s = spin_echo(n);
    let g = grid(n);
    let mut rng = Lcg(3);
    let mut maps = Maps::uniform(n, [900.0, 80.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    for i in 0..n * n {
        maps.0[0][i] = (500.0 + 800.0 * rng.next()) as f32;
        maps.0[1][i] = (50.0 + 60.0 * rng.next()) as f32;
        maps.0[2][i] = if rng.next() < 0.2 {
            0.0
        } else {
            rng.next() as f32
        };
        maps.0[4][i] = (-3.5 * rng.next()) as f32;
        maps.0[5][i] = (40.0 * rng.next()) as f32;
    }
    let p = program(&s, 3.0).unwrap();
    let worst = off_closed_form(&s, &p, &graph(&p, &g, 1e-4).unwrap(), &g, &maps);
    assert!(worst < 2e-3, "{worst}");
}

#[test]
fn threads_do_not_change_a_bit_and_noise_has_its_level() {
    let s = spin_echo(16);
    let g = grid(16);
    let p = program(&s, 3.0).unwrap();
    let graph = graph(&p, &g, 1e-4).unwrap();
    let maps = Maps::uniform(16, [900.0, 80.0, 1.0, 0.0, 0.0, 5.0, 0.9]);
    let coils = vec![C32::new(1.0, 0.0); 2 * 256];
    let run = |t| play(&p, &graph, &g, &maps.object(), None, &coils, t).unwrap();
    let (a, b) = (run(1), run(4));
    assert_eq!(a, b);
    let mut noise = vec![C32::new(0.0, 0.0); a.len()];
    add_noise(&p, &mut noise, &[0.5; 16], 3, 2).unwrap();
    let var = noise.iter().map(|v| f64::from(v.norm_sqr())).sum::<f64>() / noise.len() as f64;
    assert!((var / 0.5 - 1.0).abs() < 0.2, "{var}");
}

#[test]
fn the_concomitant_field_is_the_field_magnitude() {
    // Bernstein's first-order term at 3 T; the exact one departs from it at 6 mT.
    let g = 20e-3 * GAMMA_HZ_PER_T;
    let r = [0.1, 0.0, 0.1];
    let first = |b0: f64| GAMMA_HZ_PER_T * (20e-3f64 * 0.1).powi(2) / (2.0 * b0);
    let at = |b0| concomitant_hz([g, 0.0, 0.0], r, b0, B0Axis::Z);
    assert!((at(3.0) / first(3.0) - 1.0).abs() < 1e-3);
    assert!(
        (at(0.006) / first(0.006) - 0.739).abs() < 1e-3,
        "{}",
        at(0.006) / first(0.006)
    );
    // Across the bore: a gradient along B0 leaves half of itself on each transverse axis.
    let x = concomitant_hz([g, 0.0, 0.0], [0.0, 0.1, 0.0], 0.064, B0Axis::X);
    assert!(
        (x / (GAMMA_HZ_PER_T * 1e-6 / (2.0 * 0.064)) - 1.0).abs() < 1e-3,
        "{x}"
    );
    assert_eq!(concomitant_hz([0.0; 3], r, 0.064, B0Axis::X), 0.0);
}

#[test]
fn a_concomitant_phase_accrues_and_is_not_refocused_with_unequal_gradients() {
    // A gradient played only before the refocusing pulse leaves its phase; played on both sides
    // it cancels.
    let gx = 0.02 * GAMMA_HZ_PER_T;
    let mut g = grid(2);
    g.field_t = 0.064;
    g.offset_mm = 80.0;
    g.concomitant = Some(B0Axis::Z);
    let run = |after: f64| {
        let mut p = Program::default();
        let mut a = period(90.0, 0.0, 0.01, 0.0, None);
        a.nodes = vec![[0.005, gx, 0.0, 0.0]];
        let mut b = period(180.0, TAU / 4.0, 0.02, 0.0, Some(0));
        b.nodes = vec![[after, gx, 0.0, 0.0]];
        let mut r = readout(1, &b, 0.01, 1, 1e-5);
        r.segments[0].nodes = 1;
        p.readouts.push(r);
        p.periods.extend([a, b]);
        let maps = Maps::uniform(2, [1000.0, 100.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let mut one = maps.0[2].clone();
        one[1..].fill(0.0);
        let object = Object {
            pd: &one,
            ..maps.object()
        };
        let coils = vec![C32::new(1.0, 0.0); 4];
        play(
            &p,
            &graph(&p, &g, 0.0).unwrap(),
            &g,
            &object,
            None,
            &coils,
            1,
        )
        .unwrap()[0]
    };
    let turns = 0.005 * concomitant_hz([gx, 0.0, 0.0], g.position(0, 0), 0.064, B0Axis::Z);
    let want = C64::from_polar(1.0, TAU * turns);
    let (left, none) = (run(0.0), run(0.005));
    let got = left / none;
    assert!(turns.abs() > 0.05 && none.im.abs() < 1e-5 * none.re);
    assert!(
        (C64::new(got.re.into(), got.im.into()) - want).norm() < 1e-4,
        "{got} {want}"
    );
}
