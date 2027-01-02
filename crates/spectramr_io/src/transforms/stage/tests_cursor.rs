//! The device cursor against the host chain on the same keys: the same gates, choices, draws,
//! counters and twins; and a source scan that no stage draws from the counter undeclared.

use super::super::super::core::error::{Error, Result};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::artifacts::{RandomGhosting, RandomSpike};
use super::chain::{Gate, Host, Node};
use super::crop_pad::{CropOrPad, Pad, PadSpec};
use super::cursor::{Cursor, Next, Work};
use super::filters::RandomBlur;
use super::flip::RandomFlip;
use super::gamma_bias::{RandomBiasField, RandomGamma};
use super::intensity::RandomNoise;
use super::{DrawKey, ItemDesc, Options, Planned, Select, Stage, StageCtx};

pub(super) const ITEMS: usize = 24;

/// Stages whose own options hold no per-image map.
pub(super) fn bare(_: u32) -> Option<Options> {
    Some(Vec::new())
}

pub(super) fn subject() -> Subject<'static> {
    let image = |channels: usize, kind| {
        let v = (0..channels * 210).map(|i| 1.0 + i as f32).collect();
        let affine = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let data = Array::owned::<f32>(&[channels, 6, 7, 5], v).unwrap();
        Entry::Image(Image::held(data, affine, kind, Domain::Image).unwrap())
    };
    Subject::new(vec![
        ("input".into(), image(2, Kind::Scalar)),
        ("target".into(), image(1, Kind::Scalar)),
        ("seg".into(), image(1, Kind::Label)),
    ])
    .unwrap()
}

/// Item `r`'s context, its counter already at `r`.
pub(super) fn context(r: usize) -> StageCtx {
    let key = DrawKey {
        root: "13".into(),
        pass: 2,
        sample: format!("s{r}"),
    };
    StageCtx::new(Ok(key), r as u64, 1)
}

pub(super) struct Owned(pub(super) Subject<'static>);

impl Host for Owned {
    fn subject(&mut self) -> &mut Subject<'static> {
        &mut self.0
    }

    fn python(&mut self, _: u32, _: &mut StageCtx) -> Result<()> {
        Err(Error::Runtime("no Python here".into()))
    }
}

fn gate(name: &str, p: f64) -> Gate {
    Gate {
        p,
        name: name.into(),
    }
}

pub(super) fn node(id: u32, name: &str, p: f64, stage: Box<dyn Stage>) -> Node {
    Node::Stage {
        gate: gate(name, p),
        stage,
        records: false,
        id,
    }
}

fn chain() -> Node {
    let (select, record) = (Select::default, true);
    let flip = RandomFlip {
        axes: vec![0, 1],
        flip_probability: 0.6,
        select: select(),
        record,
    };
    let noise = RandomNoise {
        mean_range: (0.0, 0.1),
        std_range: (0.1, 0.4),
        select: select(),
        record,
    };
    let gamma = RandomGamma {
        log_range: (-0.3, 0.3),
        select: select(),
        record,
    };
    let ghosting = RandomGhosting {
        num_ghosts: (2, 5),
        axes: vec![0, 1, 2],
        intensity: (0.5, 1.0),
        restore: Some((0.1, 0.2)),
        select: select(),
        record,
    };
    let spike = RandomSpike {
        num_spikes: (0, 2),
        intensity: (1.0, 3.0),
        select: select(),
        record,
    };
    let bias = RandomBiasField {
        range: (-0.5, 0.5),
        order: 2,
        select: select(),
        record,
    };
    let blur = RandomBlur {
        ranges: [0.0, 1.0, 0.5, 2.0, 0.0, 2.0],
        select: select(),
        record,
    };
    let one_of = Node::OneOf {
        gate: gate("OneOf", 0.7),
        children: vec![
            node(1, "RandomNoise", 1.0, Box::new(noise)),
            node(2, "RandomGamma", 0.5, Box::new(gamma)),
        ],
        weights: vec![0.4, 0.6],
    };
    Node::Compose {
        gate: gate("Compose", 1.0),
        children: vec![
            node(0, "RandomFlip", 0.5, Box::new(flip)),
            one_of,
            node(3, "RandomGhosting", 0.5, Box::new(ghosting)),
            node(4, "RandomSpike", 1.0, Box::new(spike)),
            node(5, "RandomBiasField", 0.5, Box::new(bias)),
            node(6, "RandomBlur", 0.0, Box::new(gate_zero())),
            node(7, "RandomBlur", 1.0, Box::new(blur)),
        ],
    }
}

fn gate_zero() -> RandomBlur {
    RandomBlur {
        ranges: [1.0; 6],
        select: Select::default(),
        record: true,
    }
}

type Records = Vec<(String, Vec<(String, Meta)>)>;

/// What the cursor's twins say about each item, in the history's form.
fn records(next: &Next, out: &mut [Records]) {
    let Work::Images {
        twin: Some(name),
        calls,
    } = &next.work
    else {
        panic!("every stage of this chain draws a twin: {next:?}");
    };
    for (k, &r) in next.rows.iter().enumerate() {
        let drawn = (calls[0].options[k].iter())
            .filter(|(n, _)| n != "invert" && n != "spacing")
            .cloned();
        out[r].push((name.to_string(), drawn.collect()));
    }
}

#[test]
fn the_cursor_draws_what_the_host_chain_records() {
    let (chain, s) = (chain(), subject());
    let (mut want, mut counters): (Vec<Records>, Vec<u64>) = (Vec::new(), Vec::new());
    for r in 0..ITEMS {
        let (mut host, mut ctx) = (Owned(subject()), context(r));
        chain.run(&mut host, &mut ctx).unwrap();
        let h = host.0.history().iter();
        want.push(h.map(|e| (e.name.clone(), e.params.clone())).collect());
        counters.push(ctx.draws);
    }
    let mut cursor = Cursor::new(&chain, (0..ITEMS).map(context).collect()).unwrap();
    let descs: Vec<ItemDesc<'_>> = (0..ITEMS).map(|_| ItemDesc::of(&s)).collect();
    let mut got = vec![Records::new(); ITEMS];
    let mut partial = 0;
    while let Some(next) = cursor.next(&chain, &descs, &bare).unwrap() {
        partial += usize::from(next.rows.len() < ITEMS);
        records(&next, &mut got);
    }
    assert_eq!(got, want);
    assert_eq!(cursor.counters(), counters);
    assert!(partial >= 3, "the gates must split the batch");
}

#[test]
fn the_blur_call_carries_each_images_spacing() {
    let chain = node(0, "RandomBlur", 1.0, Box::new(gate_zero()));
    let s = subject();
    let mut cursor = Cursor::new(&chain, vec![context(0)]).unwrap();
    let next = cursor
        .next(&chain, &[ItemDesc::of(&s)], &bare)
        .unwrap()
        .unwrap();
    let Work::Images { calls, .. } = next.work else {
        panic!("a blur runs per image");
    };
    let names: Vec<&str> = calls.iter().map(|c| c.image.as_str()).collect();
    assert_eq!(names, ["input", "target"]);
    let spacing = Meta::Tuple([2.0, 1.0, 3.0].map(Meta::Float).to_vec());
    assert!(calls[0].options[0].contains(&("spacing".into(), spacing)));
}

#[test]
fn a_stage_without_a_plan_is_refused_before_any_draw() {
    struct Unplanned;
    impl Stage for Unplanned {
        fn planned(&self) -> Planned {
            Planned::Refused("it is planted")
        }

        fn apply(&self, _: &mut Subject<'_>, _: &mut StageCtx) -> Result<()> {
            Ok(())
        }
    }
    let tree = Node::Compose {
        gate: gate("Compose", 1.0),
        children: vec![node(0, "Unplanned", 1.0, Box::new(Unplanned))],
    };
    let e = Cursor::new(&tree, vec![context(0)]).err().unwrap();
    assert!(
        matches!(e, Error::Unsupported(ref m) if m.contains("Unplanned")),
        "{e:?}"
    );
}

#[test]
fn a_crop_publishes_the_hosts_affines_and_one_buffer_is_cropped_once() {
    let crop = |random| CropOrPad {
        target: [Some(4.0), Some(9.0), Some(5.0)],
        units: "voxels".into(),
        only_crop: false,
        only_pad: false,
        random,
        pad: Pad {
            bounds: [0; 6],
            mode: PadSpec::Number(0.0),
            select: Select::default(),
        },
        fixed: None,
        record: true,
    };
    for random in [false, true] {
        let chain = node(0, "CropOrPad", 1.0, Box::new(crop(random)));
        let mut cursor = Cursor::new(&chain, (0..ITEMS).map(context).collect()).unwrap();
        let s = subject();
        let mut desc = ItemDesc::of(&s);
        (desc.0[1].buffer, desc.0[2].buffer) = (Some(7), Some(7));
        desc.0[2].kind = desc.0[1].kind;
        let next = cursor
            .next(&chain, &vec![desc; ITEMS], &bare)
            .unwrap()
            .unwrap();
        assert_eq!(next.once, [("target".to_string(), vec!["seg".to_string()])]);
        for (r, told) in next.published.iter().enumerate() {
            let (mut host, mut ctx) = (Owned(subject()), context(r));
            chain.run(&mut host, &mut ctx).unwrap();
            for (name, affine) in &told.affines {
                assert_eq!(affine, host.0.image(name).unwrap().affine());
            }
            assert_eq!(told.affines.len(), 3);
            assert_eq!(cursor.counters()[r], ctx.draws);
        }
    }
}

/// The impl blocks that take a counter draw without declaring how a device chain plans it.
fn undeclared(source: &str) -> Vec<&str> {
    let draws = [
        "uniform(",
        "below(",
        "stream(",
        "seed(",
        "choose(",
        "instance_stream(",
    ];
    source
        .split("\nimpl ")
        .skip(1)
        .filter(|b| b.starts_with("Stage for"))
        .filter(|b| draws.iter().any(|d| b.contains(&format!("ctx.{d}"))))
        .filter(|b| !b.contains("fn planned("))
        .map(|b| b.lines().next().unwrap_or(""))
        .collect()
}

#[test]
fn every_stage_that_draws_from_the_counter_declares_its_plan() {
    let planted = "\nimpl Stage for Bad {\n fn apply() { ctx.uniform(OP, 1, 0.0, 1.0)?; }\n}\n";
    assert_eq!(undeclared(planted), ["Stage for Bad {"]);
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/src/transforms/");
    let mut scanned = 0;
    for dir in ["stage", "project"] {
        for f in std::fs::read_dir(format!("{root}{dir}")).unwrap() {
            let path = f.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            if !name.ends_with(".rs") || name.contains("tests") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            assert_eq!(undeclared(&text), Vec::<&str>::new(), "{name}");
            scanned += 1;
        }
    }
    assert!(scanned > 40);
}
