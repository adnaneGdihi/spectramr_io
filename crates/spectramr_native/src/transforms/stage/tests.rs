use super::super::super::core::error::{Error, Result};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::chain::{Gate, Host, Node};
use super::flip::RandomFlip;
use super::intensity::{Noise, RandomNoise};
use super::{DrawKey, Missing, PerImage, Select, StageCtx};

fn subject() -> Subject<'static> {
    let image = |kind| {
        let v: Vec<f32> = (0..24).map(|i| i as f32).collect();
        Image::held(
            Array::owned(&[1, 2, 3, 4], v).unwrap(),
            [[0.0; 4]; 4],
            kind,
            Domain::Image,
        )
        .unwrap()
    };
    Subject::new(vec![
        ("t1".into(), Entry::Image(image(Kind::Scalar))),
        ("seg".into(), Entry::Image(image(Kind::Label))),
    ])
    .unwrap()
}

fn ctx() -> StageCtx {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    StageCtx::new(Ok(key), 0, 1)
}

struct Owned(Subject<'static>);

impl Host for Owned {
    fn subject(&mut self) -> &mut Subject<'static> {
        &mut self.0
    }

    fn python(&mut self, _: u32, _: &mut StageCtx) -> Result<()> {
        Err(Error::Runtime("no Python here".into()))
    }
}

fn random_flip() -> Box<RandomFlip> {
    Box::new(RandomFlip {
        axes: vec![0, 1, 2],
        flip_probability: 1.0,
        select: Select::default(),
        record: true,
    })
}

#[test]
fn a_draw_without_a_scope_or_root_names_the_operation() {
    for (missing, text) in [
        (Missing::Scope, "no spectramr.data.plane.draw_scope"),
        (Missing::Root, "no SeedPlan"),
    ] {
        let mut c = StageCtx::new(Err(missing), 0, 1);
        let e = c.uniform("RandomFlip", 3, 0.0, 1.0).unwrap_err();
        assert!(
            matches!(e, Error::Runtime(ref m) if m.starts_with("RandomFlip") && m.contains(text))
        );
    }
}

#[test]
fn each_draw_advances_the_counter_and_keys_its_own_stream() {
    let mut c = ctx();
    let a = c.uniform("op", 2, 0.0, 1.0).unwrap();
    let b = c.uniform("op", 2, 0.0, 1.0).unwrap();
    assert_eq!(c.draws, 2);
    assert_ne!(a, b);
    let mut again = ctx();
    assert_eq!(again.uniform("op", 2, 0.0, 1.0).unwrap(), a);
}

#[test]
fn a_gate_of_zero_skips_without_drawing_and_one_below_one_draws_once() {
    let node = |p| Node::Stage {
        gate: Gate {
            p,
            name: "RandomFlip".into(),
        },
        stage: random_flip(),
        records: false,
        id: 3,
    };
    let mut c = ctx();
    let mut host = Owned(subject());
    node(0.0).run(&mut host, &mut c).unwrap();
    assert_eq!((c.draws, host.0.history().len()), (0, 0));
    node(0.999_999).run(&mut host, &mut c).unwrap();
    assert!(
        c.draws == 1 || c.draws == 2,
        "the gate draw, then the flip's own draw if it passed"
    );
}

#[test]
fn a_random_flip_records_its_twin_and_flips_every_selected_image() {
    let mut c = ctx();
    let mut host = Owned(subject());
    let node = Node::Stage {
        gate: Gate {
            p: 1.0,
            name: "RandomFlip".into(),
        },
        stage: random_flip(),
        records: false,
        id: 5,
    };
    node.run(&mut host, &mut c).unwrap();
    let h = host.0.history();
    assert_eq!(h.len(), 1);
    assert_eq!(h[0].name, "Flip");
    let all = Meta::Tuple(vec![Meta::Int(0), Meta::Int(1), Meta::Int(2)]);
    assert_eq!(h[0].params, vec![("axes".to_string(), all)]);
    assert_eq!(c.owners, vec![5]);
    for name in ["t1", "seg"] {
        let v = host
            .0
            .image(name)
            .unwrap()
            .data()
            .view::<f32>()
            .unwrap()
            .to_vec();
        assert_eq!(v, (0..24).rev().map(|i| i as f32).collect::<Vec<_>>());
    }
}

#[test]
fn noise_draws_per_scalar_image_and_a_missing_name_is_a_key_error() {
    let mut c = ctx();
    let mut s = subject();
    let rn = RandomNoise {
        mean_range: (0.0, 0.0),
        std_range: (0.0, 0.1),
        select: Select::default(),
        record: true,
    };
    super::Stage::apply(&rn, &mut s, &mut c).unwrap();
    assert_eq!(c.draws, 3, "mean, std and seed of the one scalar image");
    assert!(matches!(&s.history()[0].params[2].1, Meta::Map(m) if m.len() == 1 && m[0].0 == "t1"));
    let n = Noise {
        mean: PerImage::By(vec![]),
        std: PerImage::All(1.0),
        seed: PerImage::All(1),
        invert: false,
        select: Select::default(),
    };
    let e = super::Stage::apply(&n, &mut subject(), &mut ctx()).unwrap_err();
    assert!(matches!(e, Error::Key(ref k) if k == "t1"));
}
