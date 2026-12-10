use super::super::super::super::kernels::nufft::{Geometry, Plan, adjoint_into, pipe_dcf_into};
use super::super::super::super::masks::traj::{Trajectory, ramp_dcf};
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::*;

const C: usize = 2;
const A: usize = 3;
const S: usize = 16;
const H: usize = 6;
const W: usize = 5;

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn options(dcf: &str, precision: &str) -> Vec<(String, Meta)> {
    vec![
        ("kspace_key".into(), s("kspace")),
        ("trajectory_key".into(), s("trajectory")),
        ("keys".into(), Meta::List(vec![s("input"), s("target")])),
        ("density_compensation".into(), s(dcf)),
        (
            "trajectory_scale".into(),
            Meta::Float(std::f64::consts::TAU),
        ),
        ("dcf_iterations".into(), Meta::Int(10)),
        ("grid_factor".into(), Meta::Int(2)),
        ("kernel_width".into(), Meta::Int(6)),
        ("kbwidth".into(), Meta::Float(2.34)),
        ("precision_mode".into(), s(precision)),
        ("compute".into(), Meta::None),
        ("size_key".into(), s("hand")),
    ]
}

fn with(dcf: &str, k: &str, v: Meta) -> Vec<(String, Meta)> {
    let mut o = options(dcf, "single");
    o.iter_mut().find(|(n, _)| n == k).unwrap().1 = v;
    o
}

fn build(given: &[(String, Meta)]) -> std::result::Result<NufftRecon, String> {
    let args = Args::new(&NufftRecon::SPEC, given).map_err(|r| r.to_string())?;
    let built = NufftRecon::build(&args).map_err(|r| r.to_string())?;
    args.finish().map_err(|r| r.to_string())?;
    Ok(built)
}

/// The channel-stacked `(2C, A, S, 1)` k-space and the `(A, S, 3)` trajectory in [-0.45, 0.45].
fn subject(kdtype_f64: bool) -> (Subject<'static>, Vec<f32>, Vec<f32>) {
    let n = A * S;
    let re: Vec<f32> = (0..2 * C * n).map(|i| (i as f32 * 0.37).sin()).collect();
    let k = if kdtype_f64 {
        let v: Vec<f64> = re.iter().map(|&v| f64::from(v)).collect();
        Array::owned(&[2 * C, A, S, 1], v).unwrap()
    } else {
        Array::owned(&[2 * C, A, S, 1], re.clone()).unwrap()
    };
    let traj: Vec<f32> = (0..n * 3)
        .map(|i| 0.45 * ((i as f32 * 0.913).sin()))
        .collect();
    let t = Array::owned(&[A, S, 3], traj).unwrap();
    let img = Image::new(k, None, Kind::Scalar, Domain::Image).unwrap();
    let sub = Subject::new(vec![
        ("kspace".into(), Entry::Image(img)),
        (
            "trajectory".into(),
            Entry::Array {
                data: t,
                bool: false,
            },
        ),
        (
            "hand".into(),
            Entry::Meta(Meta::List(vec![Meta::Int(H as i64), Meta::Int(W as i64)])),
        ),
    ])
    .unwrap();
    (sub, re, Vec::new())
}

fn run(dcf: &str, threads: usize) -> Subject<'static> {
    let stage = build(&options(dcf, "single")).unwrap();
    let (mut sub, _, _) = subject(false);
    let mut ctx = StageCtx::new(Err(Missing::Scope), 0, threads);
    stage.apply(&mut sub, &mut ctx).unwrap();
    sub
}

fn image(sub: &Subject<'_>, k: &str) -> Vec<C32> {
    sub.image(k).unwrap().data().view::<C32>().unwrap().to_vec()
}

/// The owner's recon up to the RSS, from the kernels directly.
fn expected(dcf: &str) -> Vec<C32> {
    let (sub, re, _) = subject(false);
    let t = sub
        .array("trajectory")
        .unwrap()
        .0
        .view::<f32>()
        .unwrap()
        .to_vec();
    let scale = std::f64::consts::TAU as f32;
    let rows = t.as_chunks::<3>().0;
    let k0: Vec<f32> = rows.iter().map(|r| r[0] * scale).collect();
    let k1: Vec<f32> = rows.iter().map(|r| r[1] * scale).collect();
    let n = A * S;
    let z: Vec<C32> = (0..C * n)
        .map(|i| C32::new(re[(i / n) * 2 * n + i % n], re[(i / n) * 2 * n + n + i % n]))
        .collect();
    // The torchkbnufft defaults the arms pin: grid 2N, J = 6, kbwidth 2.34.
    let plan = Plan::new(Geometry::owner_default(H, W).unwrap(), &k0, &k1, 1).unwrap();
    let w = match dcf {
        "iterative" => {
            let mut d = vec![0.0f32; n];
            pipe_dcf_into(&plan, &k0, &k1, 10, &mut d).unwrap();
            Some(d)
        }
        "radial" => Some(ramp_dcf(
            &Trajectory {
                kx: k0.clone(),
                ky: k1.clone(),
            },
            A,
        )),
        _ => None,
    };
    let mut out = vec![C32::new(0.0, 0.0); C * H * W];
    adjoint_into(&plan, &z, w.as_deref(), &mut out, 1).unwrap();
    out
}

#[test]
fn the_explicit_geometry_and_iterations_are_read_and_refused_when_not_positive() {
    for k in ["dcf_iterations", "grid_factor", "kernel_width"] {
        let e = build(&with("iterative", k, Meta::Int(0))).err().unwrap();
        assert!(e.contains(&format!("{k} must be >= 1, got 0")), "{e}");
        let absent: Vec<_> = options("iterative", "single")
            .into_iter()
            .filter(|(n, _)| n != k)
            .collect();
        assert!(build(&absent).is_err(), "{k}");
    }
    assert!(build(&with("iterative", "kbwidth", Meta::Float(0.0))).is_err());
    let one = image(&run("iterative", 1), "input");
    let stage = build(&with("iterative", "dcf_iterations", Meta::Int(3))).unwrap();
    let (mut sub, _, _) = subject(false);
    let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
    stage.apply(&mut sub, &mut ctx).unwrap();
    assert_ne!(image(&sub, "input"), one);
}

#[test]
fn each_density_compensation_gives_the_kernels_adjoint_per_coil_on_every_key() {
    for dcf in ["none", "radial", "iterative"] {
        let sub = run(dcf, 1);
        let want = expected(dcf);
        assert_eq!(image(&sub, "input"), want, "{dcf}");
        assert_eq!(image(&sub, "target"), want, "{dcf}");
        assert_eq!(sub.image("input").unwrap().data().shape(), &[C, H, W, 1]);
    }
}

#[test]
fn a_bart_style_stage_reads_readout_major_kspace_and_builds_golden_angle_coordinates() {
    let mut o: Vec<_> = options("radial", "single")
        .into_iter()
        .filter(|(k, _)| k != "trajectory_key")
        .collect();
    o.push(("kspace_layout".into(), s("readout_major")));
    o.push(("trajectory".into(), s("golden_angle")));
    o.iter_mut()
        .find(|(k, _)| k == "trajectory_scale")
        .unwrap()
        .1 = Meta::Float(1.0);
    let stage = build(&o).unwrap();
    let (mut sub, _, _) = subject(false);
    let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
    stage.apply(&mut sub, &mut ctx).unwrap();
    assert_eq!(sub.image("input").unwrap().data().shape(), &[C, H, W, 1]);
    for (k, v) in [("kspace_layout", "spoke_major"), ("trajectory", "spiral")] {
        let mut bad = options("none", "single");
        bad.push((k.into(), s(v)));
        let e = build(&bad).err().unwrap();
        assert!(e.contains(&format!("{k} \"{v}\"")), "{e}");
    }
}

#[test]
fn the_keys_are_separate_buffers_and_the_hand_off_is_consumed() {
    let sub = run("none", 1);
    let (a, b) = (sub.image("input").unwrap(), sub.image("target").unwrap());
    assert_ne!(a.data().bytes().as_ptr(), b.data().bytes().as_ptr());
    assert!(!sub.contains("hand"));
    assert!(sub.contains("kspace") && sub.contains("trajectory"));
}

#[test]
fn the_recon_does_not_depend_on_the_thread_count() {
    for dcf in ["none", "iterative"] {
        let one = image(&run(dcf, 1), "input");
        assert_eq!(image(&run(dcf, 4), "input"), one, "{dcf}");
    }
}

#[test]
fn a_double_precision_plan_is_refused_at_build_by_name() {
    let e = build(&options("none", "double")).err().unwrap();
    assert!(e.contains("NufftAdjointRecon: precision 'double'"), "{e}");
    assert!(build(&options("none", "single")).is_ok());
}

#[test]
fn a_half_precision_plan_is_refused_at_build_by_name() {
    let e = build(&options("none", "half")).err().unwrap();
    assert!(
        e.contains("NufftAdjointRecon: precision 'half' (float16"),
        "{e}"
    );
}

#[test]
fn float64_kspace_is_refused_at_apply_by_name() {
    let stage = build(&options("none", "single")).unwrap();
    let (mut sub, _, _) = subject(true);
    let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
    let e = stage.apply(&mut sub, &mut ctx).unwrap_err().to_string();
    assert!(
        e.contains("precision 'double' (float64 k-space) is refused"),
        "{e}"
    );
}

#[test]
fn the_size_comes_from_exactly_one_of_im_size_and_size_key() {
    let mut both = options("none", "single");
    both.push((
        "im_size".into(),
        Meta::List(vec![Meta::Int(4), Meta::Int(4)]),
    ));
    assert!(
        build(&both)
            .err()
            .unwrap()
            .contains("exactly one of im_size and size_key")
    );
    let neither: Vec<_> = options("none", "single")
        .into_iter()
        .filter(|(k, _)| k != "size_key")
        .collect();
    assert!(
        build(&neither)
            .err()
            .unwrap()
            .contains("exactly one of im_size and size_key")
    );
}

#[test]
fn an_unknown_density_compensation_is_refused() {
    let e = build(&options("voronoi", "single")).err().unwrap();
    assert!(e.contains("density_compensation \"voronoi\""), "{e}");
}

#[test]
fn a_trajectory_over_other_samples_or_without_two_dims_is_refused() {
    let stage = build(&options("none", "single")).unwrap();
    for shape in [[A, S - 1, 3], [A, S, 1]] {
        let (mut sub, _, _) = subject(false);
        let n: usize = shape.iter().product();
        sub.insert_array(
            "trajectory",
            Array::owned(&shape, vec![0.0f32; n]).unwrap(),
            false,
        );
        let mut ctx = StageCtx::new(Err(Missing::Scope), 0, 1);
        let e = stage.apply(&mut sub, &mut ctx).unwrap_err().to_string();
        assert!(e.contains("the trajectory must be float32"), "{e}");
    }
}

#[test]
fn radial_compensation_needs_two_samples_per_spoke() {
    assert!(Dcf::parse("radial").is_ok());
    let stage = build(&options("radial", "single")).unwrap();
    let plan = Plan::new(stage.geometry((H, W)).unwrap(), &[0.0], &[0.0], 1).unwrap();
    let w = stage
        .weights(&plan, (&[0.0], &[0.0]), (1, 1))
        .unwrap_err()
        .to_string();
    assert!(w.contains("samples_per_spoke must be >= 2, got 1"), "{w}");
}
