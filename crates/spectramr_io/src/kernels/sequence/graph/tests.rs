//! The graph against a plain builder that takes every state, tissue and sample one by one.

use super::super::tests::{Lcg, grid, period, readout};
use super::super::{C64, Pose, Poses, turned};
use super::*;
use std::collections::HashMap;

type Amp = Vec<[C64; 3]>;

struct State {
    k: [f64; 3],
    tau: f64,
    amp: Amp,
}

fn largest(a: &Amp, slot: usize) -> f64 {
    a.iter().map(|v| v[slot].norm()).fold(0.0, f64::max)
}

fn turn(v: [C64; 3], a: f64, p: f64) -> [C64; 3] {
    let (s, c) = a.sin_cos();
    let (c2, s2) = (0.5 * (1.0 + c), 0.5 * (1.0 - c));
    let (e, i) = (C64::from_polar(1.0, p), C64::new(0.0, 1.0));
    [
        v[A] * c2 + e * e * v[B].conj() * s2 - i * e * v[Z] * s,
        v[B] * c2 + e * e * v[A].conj() * s2 - i * e * v[Z].conj() * s,
        v[Z] * c - i * 0.5 * s * (e.conj() * v[A] - e * v[B].conj()),
    ]
}

fn plain(p: &Program, g: &Grid, min: f64, unit: f64, flips: &[Vec<f64>], turns: Turns) -> Graph {
    let rows = NR * flips.len().max(1);
    let empty = |k, tau| State {
        k,
        tau,
        amp: vec![[C64::default(); 3]; rows],
    };
    let mut out = Graph::default();
    let mut now = vec![empty([0.0; 3], 0.0)];
    now[0]
        .amp
        .iter_mut()
        .for_each(|a| a[Z] = C64::new(1.0, 0.0));
    for (i, period) in p.periods.iter().enumerate() {
        out.keys.push(
            now.iter()
                .map(|s| [s.k[0], s.k[1], s.k[2], s.tau])
                .collect(),
        );
        for (r, a) in now.iter_mut().flat_map(|s| s.amp.iter_mut().enumerate()) {
            let scale = flips.get(r / NR).map_or(1.0, |f| f[i]);
            let flip = period.flip_deg * scale * REFERENCES[r % NR][2];
            *a = turn(*a, flip.to_radians(), period.phase_rad);
        }
        let (mut next, mut routes) = (vec![empty([0.0; 3], 0.0)], vec![]);
        let mut index = HashMap::from([([0i64; 4], 0usize)]);
        for r in &p.readouts[period.readouts.clone()] {
            let mut seen = vec![];
            for (s, st) in now.iter().enumerate() {
                for (from, sign) in [(A, 1.0), (B, -1.0)] {
                    let k = st.k.map(|v| v * sign);
                    let weight =
                        r.q.iter()
                            .map(|q| turns.response(g, std::array::from_fn(|a| k[a] + q[a])))
                            .fold(0.0, f64::max);
                    if (s == 0 && from == B) || largest(&st.amp, from) * weight <= min.max(1e-12) {
                        continue;
                    }
                    let t = r.t_s[r.t_s.len() / 2];
                    seen.push(Seen {
                        state: s as u32,
                        from: from as u8,
                        k,
                        own: k,
                        tau: st.tau * sign,
                        b: b_value(k, t, r.m1, r.b),
                        bt: b_tensor(k, t, r.m1, r.bt),
                    });
                }
            }
            out.seen.push(seen);
        }
        for (s, st) in now.iter().enumerate() {
            for (from, sign) in [(A, 1.0), (B, -1.0), (Z, 1.0)] {
                if (s == 0 && from == B) || largest(&st.amp, from) == 0.0 {
                    continue;
                }
                let k = st.k.map(|v| v * sign);
                let along = from == Z;
                // Nothing is added along z: -0 stays -0.
                let (at, tau) = if along {
                    (k, st.tau)
                } else {
                    let q = std::array::from_fn(|a| k[a] + period.q[a]);
                    (q, st.tau * sign + period.dt_s)
                };
                let id = key(at, tau, unit);
                let up = id.iter().find(|v| **v != 0).is_none_or(|v| *v > 0);
                let way = if up { 1.0 } else { -1.0 };
                let id = if up { id } else { id.map(|v| -v) };
                let dst = *index.entry(id).or_insert_with(|| {
                    next.push(empty(at.map(|v| v * way), tau * way));
                    next.len() - 1
                });
                let to = if along {
                    Z
                } else if up {
                    A
                } else {
                    B
                };
                for (r, amp) in st.amp.iter().enumerate() {
                    let e = (-period.dt_s / REFERENCES[r % NR][usize::from(!along)]).exp();
                    next[dst].amp[r][to] += amp[from] * e;
                }
                let (m1, b, bt) = if along {
                    ([0.0; 3], 0.0, [0.0; 6])
                } else {
                    (period.m1, period.b, period.bt)
                };
                routes.push(Route {
                    src: s as u32,
                    from: from as u8,
                    dst: dst as u32,
                    to: to as u8,
                    b: b_value(k, period.dt_s, m1, b) as f32,
                    bt: b_tensor(k, period.dt_s, m1, bt).map(|v| v as f32),
                });
            }
        }
        for (r, amp) in next[0].amp.iter_mut().enumerate() {
            amp[Z] += 1.0 - (-period.dt_s / REFERENCES[r % NR][0]).exp();
        }
        out.states = out.states.max(now.len());
        let mut new = vec![u32::MAX; next.len()];
        now = vec![];
        for (j, st) in next.into_iter().enumerate() {
            let size = [A, B, Z].map(|v| largest(&st.amp, v));
            let size = size.into_iter().fold(0.0, f64::max);
            if j == 0 || size > min {
                new[j] = now.len() as u32;
                now.push(st);
            } else {
                out.dropped = out.dropped.max(size);
            }
        }
        routes.retain(|r| new[r.dst as usize] != u32::MAX);
        routes.iter_mut().for_each(|r| r.dst = new[r.dst as usize]);
        now[0].amp.iter_mut().for_each(|a| a[B] = a[A]);
        out.routes.push(routes);
    }
    out.states = out.states.max(now.len());
    let readouts: Vec<_> = p.periods.iter().map(|p| p.readouts.clone()).collect();
    super::super::live::pruned(out, &readouts)
}

/// Eight pulses with moments along every axis, on a grid of whole steps so that ways meet.
fn drawn(rng: &mut Lcg) -> Program {
    let mut p = Program::default();
    for i in 0..8 {
        let dt = [0.005, 0.01, 0.03][(3.0 * rng.next()) as usize];
        let flip = [10.0, 60.0, 90.0, 180.0][(4.0 * rng.next()) as usize];
        let mut a = period(flip, 6.0 * rng.next(), dt, 0.0, Some(i));
        a.q = std::array::from_fn(|_| (5.0 * rng.next()).floor() * 40.0 - 80.0);
        a.m1 = a.q.map(|q| 0.4 * q * dt);
        (a.b, a.bt) = (30.0 * rng.next(), std::array::from_fn(|_| rng.next()));
        a.excitation = i;
        let mut r = readout(i, &a, 0.5 * dt, 6, 2e-4);
        r.q = r.t_s.iter().map(|t| a.q.map(|q| q * t / dt)).collect();
        if rng.next() < 0.5 {
            // kz at rest during the readout, as in most sequences.
            r.q.iter_mut().for_each(|q| q[2] = 0.5 * a.q[2]);
        }
        p.readouts.push(r);
        p.periods.push(a);
    }
    p
}

/// Every number, as text that names it to the bit.
fn same(got: &Graph, want: &Graph, what: &str) {
    let (got, want) = (format!("{got:?}"), format!("{want:?}"));
    if let Some(at) = got.bytes().zip(want.bytes()).position(|(a, b)| a != b) {
        let near = |s: &str| s[at.saturating_sub(90)..(at + 30).min(s.len())].to_string();
        panic!("{what}: {} instead of {}", near(&got), near(&want));
    }
    assert_eq!(got.len(), want.len(), "{what}");
}

#[test]
fn the_graph_is_that_of_the_plain_builder_to_the_bit() {
    let mut rng = Lcg(5);
    let (mut dropped, mut unseen, mut most) = (0, 0, 0);
    for case in 0..24 {
        let p = drawn(&mut rng);
        let g = Grid {
            slice_mm: [5.0, 40.0][case % 2],
            ..grid(16)
        };
        let layers: Vec<Vec<f64>> = (0..3)
            .map(|_| (0..p.periods.len()).map(|_| 1.2 * rng.next()).collect())
            .collect();
        for turns in [Turns::None, Turns::InPlane, Turns::Any] {
            for (min, unit) in [(0.0, SAME_K), (1e-4, SAME_K), (3e-3, 0.05), (0.03, 1.0)] {
                for flips in [&[][..], &layers] {
                    let what = format!("case {case}, {turns:?}, {min}, {}", flips.len());
                    if min == 0.0 && !flips.is_empty() {
                        continue;
                    }
                    let got = graph_layers(&p, &g, min, unit, flips, turns).unwrap();
                    let want = plain(&p, &g, min, unit, flips, turns);
                    same(&got, &want, &what);
                    dropped += usize::from(got.dropped > 0.0);
                    most = most.max(got.states);
                    let seen: usize = got.seen.iter().map(Vec::len).sum();
                    unseen += usize::from(seen < got.keys.iter().map(Vec::len).sum());
                }
            }
        }
    }
    assert!(
        dropped > 100 && unseen > 100 && most > 100,
        "{dropped} {unseen} {most}"
    );
}

#[test]
fn a_graph_split_by_the_poses_is_the_same_from_either_builder() {
    let mut rng = Lcg(9);
    let (s, c) = 0.1f64.sin_cos();
    let pose = |rot| Pose { rot, d: [1e-3; 3] };
    let about_z = pose([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]);
    let about_x = pose([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]);
    for last in [about_z, about_x] {
        let (p, g) = (drawn(&mut rng), grid(16));
        let poses = Poses {
            poses: vec![about_z, last],
            of_excitation: (0..8).map(|i| i % 2).collect(),
        };
        let turns = poses.turns();
        let split = |g0: &Graph| turned(&p, g0, &g, &poses, 1e-3, &[]).unwrap();
        let got = split(&graph_layers(&p, &g, 1e-3, SAME_K, &[], turns).unwrap());
        same(
            &got,
            &split(&plain(&p, &g, 1e-3, SAME_K, &[], turns)),
            "poses",
        );
        assert!(got.held > 10, "{}", got.held);
    }
}
