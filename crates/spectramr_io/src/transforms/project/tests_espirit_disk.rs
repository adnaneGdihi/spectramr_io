//! The disk layer of the ESPIRiT map cache: a file gives back the estimate's bytes, and any other
//! input or recipe is a miss. Damaged files and failing directories: `tests_espirit_disk_faults`.

use super::super::super::coils::espirit::Espirit;
use super::super::super::core::dtype::DType;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::espirit_disk::{Counts, Disk, ESTIMATE_VERSION, HEADER};
use super::espirit_stage::{EspiritSensitivity, Key, MapCache};
use num_complex::Complex;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

/// `(maps, magnitude)` bytes and the maps' dtype.
pub(super) type Out = (Vec<u8>, Vec<u8>, DType);

pub(super) fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_maps_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

pub(super) fn disk_only(dir: &Path) -> Arc<MapCache> {
    Arc::new(MapCache::with_disk(0, Some(Disk::new(dir).unwrap())))
}

/// `(hits, misses, rejected, writes, write_failed)`.
pub(super) fn counts(c: &MapCache) -> [u64; 5] {
    let Counts {
        hits,
        misses,
        rejected,
        writes,
        write_failed,
        ..
    } = &c.disk.as_ref().unwrap().counts;
    [hits, misses, rejected, writes, write_failed].map(|n| n.load(Relaxed))
}

/// Smooth coil profiles times integer noise: arithmetic only, so the bytes are the same anywhere.
fn values(seed: u64, [c, h, w, d]: [usize; 4]) -> Vec<Complex<f64>> {
    let mut state = seed;
    let mut draw = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 48) as f64 / 65_536.0 - 0.5
    };
    let image: Vec<_> = (0..h * w * d)
        .map(|_| Complex::new(draw(), draw()))
        .collect();
    (0..c)
        .flat_map(|i| image.iter().map(move |z| (i, *z)))
        .map(|(i, z)| {
            let profile = Complex::new(1.0 + i as f64 / 4.0, (i % 3) as f64 / 4.0);
            profile * z + Complex::new(draw(), draw()) * 0.01
        })
        .collect()
}

/// The k-space of `values` in `dtype`: complex, or interleaved real pairs.
pub(super) fn kspace(seed: u64, dtype: DType, shape: [usize; 4]) -> Array<'static> {
    let z = values(seed, shape);
    let [c, h, w, d] = shape;
    let pairs = || {
        let coil = z.chunks_exact(h * w * d);
        coil.flat_map(|p| p.iter().map(|v| v.re).chain(p.iter().map(|v| v.im)))
    };
    match dtype {
        DType::C64 => {
            let v = z.iter().map(|v| Complex::new(v.re as f32, v.im as f32));
            Array::owned(&shape, v.collect::<Vec<_>>())
        }
        DType::C128 => Array::owned(&shape, z),
        DType::F32 => Array::owned(&[2 * c, h, w, d], pairs().map(|v| v as f32).collect()),
        _ => Array::owned(&[2 * c, h, w, d], pairs().collect::<Vec<f64>>()),
    }
    .unwrap()
}

pub(super) fn stage(cache: Option<Arc<MapCache>>) -> EspiritSensitivity {
    EspiritSensitivity {
        acs_size: 12,
        kernel_size: 3,
        eigen_threshold: 0.5,
        keys: vec!["kspace".into()],
        strict: true,
        cache,
    }
}

pub(super) fn run(stage: &EspiritSensitivity, k: Array<'static>, file_id: &str) -> Out {
    let eye = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(u8::from(i == j))));
    let image = Image::held(k, eye, Kind::Scalar, Domain::Image).unwrap();
    let mut s = Subject::new(vec![
        ("kspace".into(), Entry::Image(image)),
        ("file_id".into(), Entry::Meta(Meta::Str(file_id.into()))),
    ])
    .unwrap();
    stage.apply(&mut s, &mut ctx(false, 1)).unwrap();
    let maps = s.image("sensitivity_complex").unwrap().data();
    let mag = s.image("sensitivity").unwrap().data();
    (maps.bytes().to_vec(), mag.bytes().to_vec(), maps.dtype())
}

pub(super) fn files(dir: &Path) -> Vec<PathBuf> {
    let shards = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path());
    let mut all: Vec<_> = shards
        .flat_map(|d| fs::read_dir(d).unwrap().map(|e| e.unwrap().path()))
        .collect();
    all.sort();
    all
}

pub(super) const SHAPE: [usize; 4] = [3, 20, 18, 1];

#[test]
fn maps_come_back_bitwise_for_every_source_form_and_depth() {
    for dtype in [DType::C64, DType::C128, DType::F32, DType::F64] {
        for d in [1, 2] {
            let dir = scratch(&format!("round_{}_{d}", dtype.name()));
            let k = || kspace(5, dtype, [3, 20, 18, d]);
            let want = run(&stage(None), k(), "a");
            let first = disk_only(&dir);
            assert!(run(&stage(Some(first.clone())), k(), "a") == want);
            assert_eq!(counts(&first), [0, 1, 0, 1, 0]);
            // Another process would start from a new cache; another scan's name is no other key.
            let second = disk_only(&dir);
            assert!(run(&stage(Some(second.clone())), k(), "b") == want);
            assert_eq!(counts(&second), [1, 0, 0, 0, 0], "{dtype:?} {d}");
            let wide = matches!(dtype, DType::C128 | DType::F64);
            assert_eq!(want.2, if wide { DType::C128 } else { DType::C64 });
            let [f] = &files(&dir)[..] else {
                panic!("one file")
            };
            let size = fs::metadata(f).unwrap().len();
            assert_eq!(size, (HEADER + want.0.len()) as u64);
            let written = first.disk.as_ref().unwrap().counts.bytes.load(Relaxed);
            assert_eq!(written, size);
            fs::remove_dir_all(dir).unwrap();
        }
    }
}

#[test]
fn a_kept_estimate_is_not_computed_again() {
    let dir = scratch("once");
    let e = Espirit {
        kernel_size: 3,
        sigma_threshold: 0.02,
        eigen_threshold: 0.5,
        phase_ref_coil: 0,
        max_n_keep: None,
    };
    let key = |id: &str| -> Key { (id.into(), "k".into(), vec![1, 2, 2, 1], "x".into(), vec![1]) };
    let out = ([1, 2, 2, 1], DType::C64);
    let maps = || Array::owned(&[1, 2, 2, 1], vec![Complex::new(1f32, 2.0); 4]);
    let never = || -> super::super::super::core::error::Result<Array<'static>> {
        panic!("estimated again")
    };
    for budget in [0, 1 << 20] {
        let _ = fs::remove_dir_all(&dir);
        let c = MapCache::with_disk(budget, Some(Disk::new(&dir).unwrap()));
        c.get_or(key("a"), (4, &e), out, maps).unwrap();
        let again = c.get_or(key("a"), (4, &e), out, never).unwrap();
        assert_eq!(again.bytes(), maps().unwrap().bytes());
        // Memory answers first when it holds the maps.
        assert_eq!(counts(&c)[0], u64::from(budget == 0));
        assert_eq!(c.held_count().unwrap(), usize::from(budget > 0));
        // Maps read from disk are kept in memory too.
        let d = MapCache::with_disk(budget, Some(Disk::new(&dir).unwrap()));
        d.get_or(key("a"), (4, &e), out, never).unwrap();
        assert_eq!(
            (counts(&d)[0], d.held_count().unwrap()),
            (1, usize::from(budget > 0))
        );
    }
    // Each estimator setting is in the name, the ones the stage fixes included.
    let c = disk_only(&dir);
    let others = [
        Espirit {
            kernel_size: 4,
            ..e
        },
        Espirit {
            sigma_threshold: 0.03,
            ..e
        },
        Espirit {
            eigen_threshold: 0.6,
            ..e
        },
        Espirit {
            phase_ref_coil: 1,
            ..e
        },
        Espirit {
            max_n_keep: Some(3),
            ..e
        },
    ];
    for other in &others {
        c.get_or(key("a"), (4, other), out, maps).unwrap();
    }
    c.get_or(key("a"), (5, &e), out, maps).unwrap();
    assert_eq!(counts(&c), [0, 6, 0, 6, 0]);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn another_mask_recipe_or_shape_is_a_miss() {
    let dir = scratch("keys");
    let c = disk_only(&dir);
    let st = || stage(Some(c.clone()));
    let k = || kspace(5, DType::C64, SHAPE);
    run(&st(), k(), "a");
    let mut masked = k();
    // One line of the ACS, which spans rows 4..16 of 20.
    masked.view_mut::<Complex<f32>>().unwrap()[5 * 18..6 * 18].fill(Complex::default());
    let want = run(&stage(None), masked.clone(), "a");
    assert!(
        run(&st(), masked, "a") == want,
        "served another mask's maps"
    );
    run(
        &EspiritSensitivity {
            eigen_threshold: 0.6,
            ..st()
        },
        k(),
        "a",
    );
    run(
        &EspiritSensitivity {
            kernel_size: 2,
            ..st()
        },
        k(),
        "a",
    );
    run(
        &EspiritSensitivity {
            acs_size: 13,
            ..st()
        },
        k(),
        "a",
    );
    // The same ACS bytes inside a larger plane: only the shape differs.
    let mut wide = Array::zeros::<Complex<f32>>(&[3, 20, 20, 1]).unwrap();
    let from = k();
    let (src, dst) = (
        from.view::<Complex<f32>>().unwrap(),
        wide.view_mut().unwrap(),
    );
    let rows = src.as_chunks::<18>().0.iter();
    for (row, out) in rows.zip(dst.as_chunks_mut::<20>().0) {
        out[1..19].copy_from_slice(row);
    }
    run(&st(), wide, "a");
    assert_eq!(counts(&c), [0, 6, 0, 6, 0]);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_maps_are_the_ones_this_estimator_version_wrote() {
    let (maps, ..) = run(&stage(None), kspace(5, DType::C64, SHAPE), "a");
    assert_eq!(
        (
            ESTIMATE_VERSION,
            &blake2b_simd::blake2b(&maps).to_hex()[..32]
        ),
        (1, "140d0a193ba02c2c85514a1f3cfddb1e"),
        "the maps' bits moved: raise ESTIMATE_VERSION and pin the new digest, or a kept file of \
         the old estimator is served as this one's"
    );
}
