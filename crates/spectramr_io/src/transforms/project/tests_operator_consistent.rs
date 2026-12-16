//! `operator_consistent.rs` / `operator_sim.rs`: the grid elements against index math, the floored
//! SENSE combine, the refusals, the draw scope and the thread bytes (the whole re-simulation is
//! in `tests_operator_consistent_b`).

use super::super::super::coils::combine::sense_floor_threads;
use super::super::super::kernels::linalg::C64;
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::layout::PeAxis;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::operator_consistent::{Given, OperatorConsistent};
use super::operator_sim::{Element, Group, apply_element};
use super::tests_replaying::Replaying;
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub(super) fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut v = vec![0f32; n];
    Stream::from_seed(seed).fill_normal_f32(0, &mut v).unwrap();
    v
}

fn image(a: Array<'static>) -> Entry<'static> {
    Entry::Image(Image::held(a, EYE, Kind::Scalar, ImageDomain::Image).unwrap())
}

/// `(C, W, H, D)` complex maps (zero on the first W column), interleaved k-space, a magnitude.
pub(super) fn subject([c, w, h, d]: [usize; 4]) -> Subject<'static> {
    let n = c * w * h * d;
    let v = normals(2 * n, 1);
    let maps: Vec<Complex<f32>> = (0..n)
        .map(|i| {
            if (i / (h * d)) % w == 0 {
                Complex::new(0.0, 0.0)
            } else {
                Complex::new(v[2 * i], v[2 * i + 1])
            }
        })
        .collect();
    let mag: Vec<f32> = maps
        .iter()
        .map(|z| crate::kernels::math::exact::cabs(*z))
        .collect();
    let k = normals(2 * n, 2);
    Subject::new(vec![
        (
            "kspace".into(),
            image(Array::owned(&[2 * c, w, h, d], k).unwrap()),
        ),
        (
            "sensitivity_complex".into(),
            image(Array::owned(&[c, w, h, d], maps).unwrap()),
        ),
        (
            "sensitivity".into(),
            image(Array::owned(&[c, w, h, d], mag).unwrap()),
        ),
        ("file_id".into(), Entry::Meta(Meta::Str("scan".into()))),
    ])
    .unwrap()
}

/// The owner's draws as the binding replays them: the element, and each key's normals as
/// float64 `(n, 2)` pairs.
fn replay(g: Given) -> Vec<(&'static str, &'static str, Meta)> {
    let (group, (a, b)) = (g.element.group.value(), g.element.shift);
    let element = Meta::Tuple(vec![
        Meta::Str(group.into()),
        Meta::Tuple(vec![Meta::Int(a), Meta::Int(b)]),
    ]);
    let noise = (g.noise.into_iter())
        .map(|(k, w)| {
            let n = w.len();
            let values = w.iter().flat_map(|z| [z.re, z.im]).collect();
            let shape = vec![n, 2];
            (
                k,
                Meta::Floats {
                    shape,
                    values,
                    f32: false,
                },
            )
        })
        .collect();
    let op = "OperatorConsistentAugmentation";
    vec![(op, "element", element), (op, "noise", Meta::Map(noise))]
}

pub(super) fn stage(groups: Vec<Group>, c: usize, given: Option<Given>) -> Op {
    Replaying(op(groups, c), given.map(replay).unwrap_or_default())
}

pub(super) type Op = Replaying<OperatorConsistent>;

pub(super) fn op(groups: Vec<Group>, c: usize) -> OperatorConsistent {
    let mut chol = vec![C64::new(0.0, 0.0); c * c];
    for i in 0..c {
        for j in 0..=i {
            chol[i * c + j] = if i == j {
                C64::new(1.0 + i as f64, 0.0)
            } else {
                C64::new(0.3, -0.2)
            };
        }
    }
    OperatorConsistent {
        groups,
        sigma: 1.5,
        max_shift: 2,
        pe: PeAxis::W,
        kspace_keys: vec!["kspace".into()],
        source_key: "kspace".into(),
        run_seed: Some(3),
        chol,
        noise_scale: 0.5,
        non_coil: vec!["mask".into()],
    }
}

/// The source `(pe, ro)` an output `(pe, ro)` reads.
type Src = fn(usize, usize) -> (usize, usize);

#[test]
fn grid_elements_are_the_owners_index_maps() {
    let sh = [2, 3, 4, 4];
    let n: usize = sh.iter().product();
    let x = Array::owned(&sh, (0..n as i32).collect::<Vec<i32>>()).unwrap();
    let at = |d: usize, c: usize, p: usize, r: usize| ((d * 3 + c) * 4 + p) * 4 + r;
    let cases: [(Group, (i64, i64), Src); 4] = [
        (Group::FlipPe, (0, 0), |p, r| (3 - p, r)),
        (Group::FlipRo, (0, 0), |p, r| (p, 3 - r)),
        (Group::Shift, (1, -2), |p, r| ((p + 3) % 4, (r + 2) % 4)),
        (Group::Rot90, (0, 0), |p, r| (r, 3 - p)),
    ];
    for (group, shift, src) in cases {
        let out = apply_element(&x, Element { group, shift }, 1).unwrap();
        let v = out.view::<i32>().unwrap();
        for (d, c, p, r) in (0..2)
            .flat_map(|d| (0..3).flat_map(move |c| (0..16).map(move |q| (d, c, q / 4, q % 4))))
        {
            let (sp, sr) = src(p, r);
            assert_eq!(
                v[at(d, c, p, r)],
                at(d, c, sp, sr) as i32,
                "{group:?} at {p},{r}"
            );
        }
    }
    let rect = Array::owned(&[1, 1, 2, 3], vec![0f32; 6]).unwrap();
    let e = apply_element(
        &rect,
        Element {
            group: Group::Rot90,
            shift: (0, 0),
        },
        1,
    )
    .unwrap_err();
    assert_eq!(e.to_string(), "rot90 needs a square grid, got (2, 3).");
}

#[test]
fn the_floored_sense_combine_is_the_owners_clamp() {
    let (c, post) = (3, 5);
    let v = normals(4 * c * post, 9);
    let img: Vec<Complex<f64>> = (0..c * post)
        .map(|i| Complex::new(f64::from(v[2 * i]), f64::from(v[2 * i + 1])))
        .collect();
    let maps: Vec<Complex<f64>> = (0..c * post)
        .map(|i| {
            if i % post == 0 {
                Complex::new(1e-4, 0.0)
            } else {
                Complex::new(f64::from(v[2 * c * post + i]), 0.5)
            }
        })
        .collect();
    let mut out = vec![Complex::new(0.0, 0.0); post];
    sense_floor_threads(&img, &maps, (1, c, post), (1, post, 1), 1e-2, &mut out, 1).unwrap();
    let den: Vec<f64> = (0..post)
        .map(|q| (0..c).map(|ch| maps[ch * post + q].norm_sqr()).sum())
        .collect();
    let floor = 1e-2 * den.iter().cloned().fold(f64::MIN, f64::max);
    for q in 0..post {
        let num: Complex<f64> = (0..c)
            .map(|ch| img[ch * post + q] * maps[ch * post + q].conj())
            .sum();
        let want = num / den[q].max(floor);
        assert!(
            crate::kernels::math::exact::cabs(out[q] - want)
                <= 1e-12 * crate::kernels::math::exact::cabs(want).max(1.0),
            "{q}"
        );
    }
}

#[test]
fn refusals_are_the_owners() {
    let e = |mut s: Subject<'static>, st: Op| {
        st.apply(&mut s, &mut ctx(true, 1)).unwrap_err().to_string()
    };
    let el = || {
        Some(Given {
            element: Element {
                group: Group::FlipPe,
                shift: (0, 0),
            },
            noise: vec![],
        })
    };
    assert!(
        e(subject([3, 4, 4, 1]), stage(vec![Group::FlipPe], 4, None))
            .contains("coil dimension shape[-3]=3 does not match the covariance (4 coils)")
    );
    assert!(
        e(subject([2, 5, 4, 1]), stage(vec![Group::Rot90], 2, None))
            .contains("rot90 needs a square grid, got (5, 4).")
    );
    let mut stray = subject([2, 4, 4, 1]);
    stray.insert(
        "input".into(),
        image(Array::owned(&[1, 4, 4, 1], vec![0f32; 16]).unwrap()),
    );
    assert!(
        e(stray, stage(vec![Group::FlipPe], 2, el()))
            .contains("would leave ['input'] in the old pose")
    );
    let mut gone = subject([2, 4, 4, 1]);
    gone.remove("sensitivity_complex").unwrap();
    assert!(
        e(gone, stage(vec![Group::FlipPe], 2, el()))
            .contains("needs ['sensitivity_complex'] in the subject")
    );
    let mut real = subject([2, 4, 4, 1]);
    real.insert(
        "sensitivity_complex".into(),
        image(Array::owned(&[2, 4, 4, 1], vec![1f32; 32]).unwrap()),
    );
    assert!(
        e(real, stage(vec![Group::FlipPe], 2, el()))
            .contains("must be complex coil maps, got torch.float32.")
    );
    assert_eq!(
        Group::parse("nope").unwrap_err().to_string(),
        "'nope' is not a valid GridGroup"
    );
}

#[test]
fn a_draw_outside_a_draw_scope_raises() {
    let mut s = subject([2, 4, 4, 1]);
    let err = stage(vec![Group::Shift], 2, None)
        .apply(&mut s, &mut ctx(false, 1))
        .unwrap_err();
    assert!(err.to_string().contains("draw_scope"), "{err}");
}

#[test]
fn native_draws_repeat_and_give_the_same_bytes_at_one_and_four_threads() {
    let run = |t: usize| {
        let mut s = subject([4, 128, 96, 4]);
        let st = stage(vec![Group::FlipPe, Group::FlipRo, Group::Shift], 4, None);
        st.apply(&mut s, &mut ctx(true, t)).unwrap();
        let k = s.image("kspace").unwrap().data().bytes().to_vec();
        let m = s
            .image("sensitivity_complex")
            .unwrap()
            .data()
            .bytes()
            .to_vec();
        (k, m)
    };
    let one = run(1);
    assert!(one == run(4));
    assert!(one == run(1));
}
