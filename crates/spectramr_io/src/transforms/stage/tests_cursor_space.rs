//! The spatial stages planned for a device batch against the host stage: the affines published, the
//! draws and twins, and what each image's call is given.

use super::super::super::sample::subject::Meta;
use super::super::project::truncation::KSpaceTruncation;
use super::super::warp::{AffineParams, Target};
use super::crop_pad::{Crop, Pad, PadSpec};
use super::cursor::{Cursor, Next, Work};
use super::resample::{Onto, RandomAnisotropy, Resample, Resize};
use super::tests_cursor::{ITEMS, Owned, bare, context, node, subject};
use super::warp::{Affine, Elastic, PadValue, RandomAffine, RandomElastic};
use super::{ItemDesc, Options, Planned, Select, Stage};

type Make = fn() -> Box<dyn Stage>;

fn affine() -> Affine {
    Affine {
        params: AffineParams {
            scales: [1.0; 3],
            degrees: [0.0; 3],
            translation: [0.0; 3],
            image_centre: true,
            invert: false,
        },
        image_interp: "linear".into(),
        label_interp: "nearest".into(),
        pad_value: PadValue::Minimum,
        pad_label: 3.0,
        check_shape: true,
        select: Select::default(),
    }
}

fn random_affine() -> Box<dyn Stage> {
    Box::new(RandomAffine {
        scales: [0.9, 1.1, 0.8, 1.2, 1.0, 1.1],
        degrees: [-10.0, 10.0, -5.0, 5.0, 0.0, 0.0],
        translation: [-2.0, 2.0, 0.0, 1.0, 0.0, 0.0],
        isotropic: false,
        twin: affine(),
        record: true,
    })
}

fn elastic(interp: &str) -> RandomElastic {
    RandomElastic {
        control: [5, 5, 5],
        locked: 1,
        twin: Elastic {
            shape: [0; 4],
            points: Vec::new(),
            max_displacement: [0.4; 3],
            invert: false,
            image_interp: interp.into(),
            label_interp: "nearest".into(),
            select: Select::default(),
        },
        record: true,
    }
}

fn anisotropy() -> Box<dyn Stage> {
    Box::new(RandomAnisotropy {
        axes: vec![0, 1, 2],
        range: (1.5, 3.0),
        image_interp: "linear".into(),
        scalars_only: true,
        select: Select::default(),
        record: true,
    })
}

fn resample(onto: Onto) -> Box<dyn Stage> {
    Box::new(Resample {
        onto,
        skip: None,
        image_interp: "linear".into(),
        label_interp: "nearest".into(),
        scalars_only: true,
        antialias: false,
        select: Select::default(),
    })
}

fn resize(target: [i64; 3]) -> Box<dyn Stage> {
    Box::new(Resize {
        target,
        image_interp: "linear".into(),
        label_interp: "nearest".into(),
        select: Select::default(),
        record: false,
    })
}

const STAGES: [(&str, Make); 9] = [
    ("Crop", || {
        Box::new(Crop {
            bounds: [1, 0, 2, 1, 0, 1],
            select: Select::default(),
        })
    }),
    ("Pad", || {
        Box::new(Pad {
            bounds: [1, 0, 2, 1, 0, 1],
            mode: PadSpec::Number(0.0),
            select: Select::default(),
        })
    }),
    ("Resample", || {
        resample(Onto::Fixed(Target::Spacing([1.3, 2.0, 2.1])))
    }),
    ("Resample", || resample(Onto::Image("seg".into()))),
    ("Resize", || resize([4, 9, -1])),
    ("Resize", || resize([5, 3, 11])),
    ("KSpaceTruncation", || {
        Box::new(KSpaceTruncation {
            size: (4, 5),
            kspace_dataset: true,
        })
    }),
    ("RandomAnisotropy", anisotropy),
    ("RandomAffine", random_affine),
];

fn first(name: &str, stage: Box<dyn Stage>, r: usize) -> (Next, u64) {
    let s = subject();
    let chain = node(0, name, 1.0, stage);
    let mut cursor = Cursor::new(&chain, vec![context(r)]).unwrap();
    let next = cursor.next(&chain, &[ItemDesc::of(&s)], &bare).unwrap();
    (next.unwrap(), cursor.counters()[0])
}

#[test]
fn a_spatial_stage_publishes_the_affines_the_host_stage_leaves() {
    for (name, make) in STAGES {
        for r in 0..ITEMS {
            let (mut host, mut ctx) = (Owned(subject()), context(r));
            if name == "KSpaceTruncation" {
                // The host refuses a label map of the image domain.
                host.0.image_mut("seg").unwrap().kind = super::super::super::sample::Kind::Scalar;
            }
            node(0, name, 1.0, make()).run(&mut host, &mut ctx).unwrap();
            let (next, draws) = first(name, make(), r);
            assert_eq!(draws, ctx.draws, "{name}");
            let mut left = ItemDesc::of(&subject()).0.len();
            for image in ItemDesc::of(&host.0).0 {
                let told = next.published[0].affines.iter().find(|a| a.0 == image.name);
                let was = subject();
                let before = *was.image(image.name).unwrap().affine();
                assert_eq!(
                    told.map_or(before, |a| a.1),
                    *image.affine,
                    "{name} {}",
                    image.name
                );
                left -= 1;
            }
            assert_eq!(left, 0);
        }
    }
}

fn given<'a>(options: &'a Options, name: &str) -> &'a Meta {
    let last = options.iter().rev().find(|(n, _)| n == name);
    &last.unwrap_or_else(|| panic!("no option {name}")).1
}

#[test]
fn a_drawn_affine_is_the_recorded_twin_and_a_label_map_keeps_its_own_rules() {
    for r in 0..ITEMS {
        let (mut host, mut ctx) = (Owned(subject()), context(r));
        let chain = node(0, "RandomAffine", 1.0, random_affine());
        chain.run(&mut host, &mut ctx).unwrap();
        let record = &host.0.history()[0];
        let Work::Images { twin, calls } = first("RandomAffine", random_affine(), r).0.work else {
            panic!("a warp runs per image");
        };
        assert_eq!((twin, record.name.as_str()), (Some("Affine"), "Affine"));
        for call in &calls {
            let options = &call.options[0];
            assert_eq!(options[..3], record.params[..]);
            let label = call.image == "seg";
            let interp = Meta::Str(if label { "nearest" } else { "linear" }.into());
            let pad = if label {
                Meta::Float(3.0)
            } else {
                Meta::Str("minimum".into())
            };
            assert_eq!(*given(options, "image_interpolation"), interp);
            assert_eq!(*given(options, "default_pad_value"), pad);
            assert!(
                matches!(given(options, "affine"), Meta::Floats { values, .. }
                if values[0] == 2.0 && values[10] == 3.0)
            );
        }
        assert_eq!(calls.len(), 3);
    }
}

#[test]
fn an_elastic_warp_keys_every_image_by_the_hosts_one_stream() {
    let mut ctx = context(4);
    let seed = ctx.stream("RandomElasticDeformation").unwrap().seed();
    let (next, _) = first("RandomElasticDeformation", Box::new(elastic("linear")), 4);
    let Work::Images { twin: None, calls } = next.work else {
        panic!("the warp keeps its own options");
    };
    assert_eq!(calls.len(), 3);
    assert!(calls.iter().all(|c| c.seeds == Some(vec![seed])));
    assert!(matches!(elastic("bspline").planned(), Planned::Refused(_)));
}

#[test]
fn anisotropy_on_two_grids_is_refused() {
    let s = subject();
    let mut item = ItemDesc::of(&s);
    let mut other = *item.0[1].affine;
    other[0][3] = 9.0;
    item.0[1].affine = &other;
    let e = anisotropy().draw(&item, &mut context(0)).unwrap_err();
    assert!(e.to_string().contains("on one grid"), "{e}");
}
