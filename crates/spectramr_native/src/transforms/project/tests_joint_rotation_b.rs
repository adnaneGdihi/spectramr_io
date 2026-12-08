//! `joint_rotation.rs`: the option refusals and the thread bytes (helpers in `tests_joint_rotation`).

use super::super::super::sample::Kind;
use super::super::super::sample::array::Array;
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::joint_rotation::{Element, JointRotation};
use super::tests_joint_rotation::{stage, subject, values};
use num_complex::Complex;

#[test]
fn bad_options_raise_by_name() {
    assert!(
        JointRotation::parse("SE3", "uniform")
            .unwrap_err()
            .to_string()
            .contains("Unsupported group 'SE3'")
    );
    assert!(
        JointRotation::parse("SO2", "normal")
            .unwrap_err()
            .to_string()
            .contains("angle_distribution 'normal'")
    );
    let mut s = subject(vec![(
        "input",
        Array::owned(&[1, 4, 4, 1], values(16, 3)).unwrap(),
        Kind::Scalar,
    )]);
    let given = Some(Element {
        angle: 0.1,
        shift: (0, 0),
    });
    let e = stage(true, -2, given)
        .apply(&mut s, &mut ctx(false, 1))
        .unwrap_err();
    assert!(e.to_string().contains("from=2 >= to=-1"), "{e}");
    let mut none = subject(vec![(
        "input",
        Array::owned(&[1, 4, 4, 1], values(16, 3)).unwrap(),
        Kind::Scalar,
    )]);
    none.remove("file_id").unwrap();
    let e = stage(false, 4, given)
        .apply(&mut none, &mut ctx(true, 1))
        .unwrap_err();
    assert!(e.to_string().contains("file_id"), "{e}");
}

#[test]
fn rotation_gives_the_same_bytes_at_one_and_four_threads() {
    let sh = [2, 128, 96, 8];
    let n: usize = sh.iter().product();
    let build = || {
        let z: Vec<Complex<f32>> = values(2 * n, 5)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| Complex::new(p[0], p[1]))
            .collect();
        subject(vec![("input", Array::owned(&sh, z).unwrap(), Kind::Scalar)])
    };
    let run = |t: usize| {
        let mut s = build();
        stage(true, 3, None)
            .apply(&mut s, &mut ctx(true, t))
            .unwrap();
        s.image("input").unwrap().data().bytes().to_vec()
    };
    assert!(run(1) == run(4));
}
