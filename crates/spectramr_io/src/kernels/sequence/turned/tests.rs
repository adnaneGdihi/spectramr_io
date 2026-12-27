use super::super::tests::{Lcg, Maps, SLICE, assert_close, grid, period, readout};
use super::super::{C32, C64, Pose, Turns, graph, graph_layers, play_posed};
use super::*;

fn about(axis: usize, deg: f64) -> Pose {
    let (s, c) = deg.to_radians().sin_cos();
    let (i, j) = ((axis + 1) % 3, (axis + 2) % 3);
    let mut rot = [[0.0; 3]; 3];
    rot[axis][axis] = 1.0;
    (rot[i][i], rot[i][j], rot[j][i], rot[j][j]) = (c, -s, s, c);
    Pose { rot, d: [0.0; 3] }
}

fn moving(poses: Vec<Pose>, of_excitation: Vec<usize>) -> Poses {
    Poses {
        poses,
        of_excitation,
    }
}

/// Every spin of the four cells on its own, carried through the poses of the object.
fn spins(p: &Program, poses: &Poses, g: &Grid, t1: f64, t2: f64) -> Vec<C64> {
    const COUNT: usize = 1500;
    let mut out = vec![C64::default(); p.samples()];
    for i in 0..4 * COUNT {
        let mut at = g.position(i % 2, i / 2 % 2);
        at[2] = (((i / 4) as f64 + 0.5) / COUNT as f64 - 0.5) * SLICE;
        let mut m = [0.0f64, 0.0, 1.0];
        let mut sample = 0;
        for period in &p.periods {
            let (sin, cos) = period.flip_deg.to_radians().sin_cos();
            let u = [period.phase_rad.cos(), period.phase_rad.sin(), 0.0];
            let dot = u[0] * m[0] + u[1] * m[1];
            let cross = [u[1] * m[2], -u[0] * m[2], u[0] * m[1] - u[1] * m[0]];
            m = std::array::from_fn(|a| m[a] * cos + cross[a] * sin + u[a] * dot * (1.0 - cos));
            let r = poses.poses[poses.of_excitation[period.excitation]].apply(at);
            let free = |t: f64, q: [f64; 3]| {
                let turns: f64 = (0..3).map(|a| q[a] * r[a]).sum();
                C64::new(m[0], m[1]) * C64::from_polar((-t / t2).exp(), -TAU * turns)
            };
            for r in &p.readouts[period.readouts.clone()] {
                for (t, q) in r.t_s.iter().zip(&r.q) {
                    out[sample] += free(*t, *q) * C64::new(0.0, 0.25) / COUNT as f64;
                    sample += 1;
                }
            }
            let xy = free(period.dt_s, period.q);
            m = [xy.re, xy.im, 1.0 + (m[2] - 1.0) * (-period.dt_s / t1).exp()];
        }
    }
    out
}

#[test]
fn a_cell_that_turns_returns_what_its_spins_do() {
    let mut rng = Lcg(11);
    // Cells of half a millimetre resolve every moment below.
    let g = Grid {
        fov_mm: (1.0, 1.0),
        ..grid(2)
    };
    for case in 0..6 {
        let mut p = Program::default();
        for i in 0..6 {
            let dt = 0.004 + 0.02 * rng.next();
            let qz = (rng.next() - 0.4) * 2.0 / SLICE;
            let mut q = period(150.0 * rng.next() + 5.0, TAU * rng.next(), dt, qz, Some(i));
            q.excitation = i;
            p.readouts.push(readout(i, &q, 0.5 * dt, 5, 2e-4));
            p.periods.push(q);
        }
        let mut turn = || about(case % 3, 60.0 * (rng.next() - 0.5));
        let poses = moving(vec![turn(), turn(), turn()], vec![0, 0, 1, 1, 2, 0]);
        let (t1, t2) = (0.5, 0.08);
        let turns = poses.turns();
        let written = graph_layers(&p, &g, 1e-6, super::super::SAME_K, &[], turns).unwrap();
        let split = turned(&p, &written, &g, &poses, 1e-6, &[]).unwrap();
        let maps = Maps::uniform(2, [5e2, 80.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        // Three poses, each with the fields as they are.
        let (b0, b1, coils) = ([0f32; 12], [1f32; 12], [C32::new(1.0, 0.0); 12]);
        let mut object = maps.object();
        (object.b0_hz, object.b1) = (&b0, &b1);
        let got = play_posed(&p, &split, &g, &poses, &object, None, None, &coils, 1).unwrap();
        let got: Vec<C64> = got
            .iter()
            .map(|v| C64::new(v.re.into(), v.im.into()) / 2.0)
            .collect();
        assert_close(&got, &spins(&p, &poses, &g, t1, t2), 3e-5);
    }
}

#[test]
fn a_pose_held_all_along_splits_nothing() {
    let g = grid(2);
    let mut p = Program::default();
    for i in 0..5 {
        let q = period(40.0, 0.0, 0.01, 0.4 / SLICE, Some(i));
        p.readouts.push(readout(i, &q, 0.005, 5, 2e-4));
        p.periods.push(q);
    }
    let poses = moving(vec![about(2, 20.0)], vec![0]);
    let written = graph(&p, &g, 1e-4).unwrap();
    let split = turned(&p, &written, &g, &poses, 1e-4, &[]).unwrap();
    assert_eq!(split.held, written.held);
    assert_eq!((split.merged, split.dropped), (0.0, written.dropped));
    let count = |g: &Graph| -> Vec<usize> { g.routes.iter().map(Vec::len).collect() };
    assert_eq!(count(&split)[..4], count(&written)[..4]);
}

#[test]
fn how_an_object_turns_follows_from_its_poses() {
    let still = about(0, 0.0);
    let mut shifted = still;
    shifted.d = [1e-3; 3];
    assert_eq!(Poses::default().turns(), Turns::None);
    assert_eq!(moving(vec![still, shifted], vec![]).turns(), Turns::None);
    assert_eq!(
        moving(vec![still, about(2, 1.0)], vec![]).turns(),
        Turns::InPlane
    );
    assert_eq!(
        moving(vec![about(2, 1.0), about(1, 1.0)], vec![]).turns(),
        Turns::Any
    );
    assert_eq!(Turns::from_name("any").unwrap(), Turns::Any);
    assert!(Turns::from_name("out").is_err());
}
