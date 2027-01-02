//! `learned_pattern` is the configured file or an error naming it, never the owner's centre patch
//! plus random bins (planted below: the old fallback must fail the "equals the file" check).

use super::super::core::dtype::DType;
use super::super::core::npy_writer::{descr, header};
use super::family::Family;
use super::learned::Pattern;
use super::schedule::Schedule;
use super::timestep::Scheduled;
use std::sync::Arc;

/// Writes `bytes` as a `.npy` of `dtype`/`shape` under the system temp dir; returns its path.
fn npy(name: &str, dtype: DType, fortran: bool, shape: &[usize], bytes: &[u8]) -> String {
    let dir = std::env::temp_dir().join(format!("l9g_learned_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join(name);
    let mut f = header(&descr(dtype, false).unwrap(), fortran, shape).unwrap();
    f.extend_from_slice(bytes);
    std::fs::write(&p, f).unwrap();
    p.to_string_lossy().into_owned()
}

fn checker(h: usize, w: usize) -> Vec<u8> {
    (0..h * w)
        .map(|i| u8::from((i / w + i % w).is_multiple_of(3)))
        .collect()
}

#[test]
fn the_mask_is_the_file() {
    let (h, w) = (12, 10);
    let want = checker(h, w);
    let path = npy("u8.npy", DType::U8, false, &[1, h, w], &want);
    let f = Family::LearnedPattern {
        pattern: Arc::new(Pattern::load(&path).unwrap()),
    };
    let mut m = vec![7u8; h * w];
    f.mask_into(h, w, &Default::default(), &mut m).unwrap();
    assert_eq!(m, want);
    // float32 with NaN counts as sampled (torch `.bool()`), zeros do not.
    let vals: Vec<f32> = want
        .iter()
        .map(|&b| if b != 0 { f32::NAN } else { 0.0 })
        .collect();
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let p = Pattern::load(&npy("f32.npy", DType::F32, false, &[h, w], &bytes)).unwrap();
    assert_eq!(p.bits, want);
}

#[test]
fn fortran_order_and_nearest_resize() {
    let (h, w) = (4, 6);
    let c = checker(h, w);
    let f: Vec<u8> = (0..h * w).map(|i| c[(i % h) * w + i / h]).collect();
    let p = Pattern::load(&npy("f.npy", DType::U8, true, &[h, w], &f)).unwrap();
    assert_eq!(p.bits, c);
    let mut up = vec![0u8; 8 * 12];
    p.mask_into(8, 12, &mut up).unwrap();
    for (i, &v) in up.iter().enumerate() {
        assert_eq!(v, c[(i / 12 / 2) * w + (i % 12) / 2], "bin {i}");
    }
}

#[test]
fn every_failure_raises_naming_the_path() {
    let missing = std::env::temp_dir().join("l9g_no_such_pattern.npy");
    let missing = missing.to_string_lossy().into_owned();
    let bad_shape = npy("three.npy", DType::U8, false, &[2, 3, 3], &[1; 18]);
    let cplx = npy("c.npy", DType::C64, false, &[2, 2], &[0; 32]);
    for p in [
        missing.as_str(),
        "x/pattern.pt",
        "x/pattern.pth",
        "x/pattern.txt",
        &bad_shape,
        &cplx,
    ] {
        let e = Pattern::load(p).unwrap_err().to_string();
        assert!(e.contains(p), "{p}: {e}");
    }
}

#[test]
fn planted_owner_fallback_is_rejected() {
    // The owner's fallback: a centre patch of max(0.04, f / 10) and random bins up to f, with no
    // file read. It must not equal the configured pattern.
    let (h, w) = (16, 16);
    let want = checker(h, w);
    let mut fallback = vec![0u8; h * w];
    super::rules::center_patch(&mut fallback, h, w, 0.04).unwrap();
    assert_ne!(fallback, want, "the fallback must not pass for the file");
}

#[test]
fn a_scheduled_pattern_is_the_file_at_every_timestep() {
    let (h, w, t) = (12, 10, 6);
    let path = npy("sched.npy", DType::U8, false, &[h, w], &checker(h, w));
    let s = Scheduled {
        family: Family::LearnedPattern {
            pattern: Arc::new(Pattern::load(&path).unwrap()),
        },
        schedule: Schedule::new("linear", t, 1.0, 8.0, 2.0, None, None).unwrap(),
    };
    for step in 0..t as i64 {
        assert_eq!(s.at(step).unwrap(), s.family);
    }
    assert!(s.at(t as i64).is_err());
}
