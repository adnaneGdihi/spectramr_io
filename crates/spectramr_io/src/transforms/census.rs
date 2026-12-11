//! The stage census: every row of `stage_kinds::STAGES` built from a caller's options and timed
//! on a synthetic subject of a declared shape, so a new row is measured by construction. A row
//! that cannot be built or applied reports why; none is skipped silently.
//!
//! Shapes (torchio `(C, X, Y, Z)`): `mc2d` one 16-coil 320x320 slice (complex64 `input` in image
//! space, complex64 `kspace`, float32 `target`), `real2d` a float32 320x320 slice, `vol3d` a
//! float32 256x256x96 volume. Every subject carries `file_id` and `slice_index`, which the
//! per-sample streams key on. Timing: the subject is cloned outside the clock; one `apply` is
//! timed per rep after `warmup` untimed calls. Peak memory: two subjects (template and clone).

use super::super::sample::args::Args;
use super::super::sample::array::Array;
use super::super::sample::subject::{Entry, Meta, Subject};
use super::super::sample::{Domain, Image, Kind};
use super::stage::{DrawKey, Stage, StageCtx};
use super::stage_kinds::{Row, STAGES};
use num_complex::Complex;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Instant;

/// The shapes a census row may run on.
pub const SHAPES: [&str; 3] = ["mc2d", "real2d", "vol3d"];

/// One row's options and the shapes to time it on.
#[derive(Clone, Debug, Default)]
pub struct Fixture {
    pub options: Vec<(String, Meta)>,
    pub shapes: Vec<String>,
}

/// The timing of one (row, shape), or why it has none.
#[derive(Clone, Debug)]
pub struct Timing {
    pub kind: &'static str,
    pub shape: String,
    pub result: Result<Measured, String>,
}

#[derive(Clone, Debug)]
pub struct Measured {
    /// Seconds per call: median, minimum and interquartile range of the timed reps.
    pub median: f64,
    pub min: f64,
    pub iqr: f64,
    /// Image bytes in the subject before and after the call.
    pub bytes_in: usize,
    pub bytes_out: usize,
}

/// Deterministic noise in [-1, 1) from a 64-bit LCG; synthetic data needs no Philox stream.
fn normals(seed: u64, n: usize) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((x >> 40) as f32) / ((1u64 << 23) as f32) - 1.0
        })
        .collect()
}

fn real(seed: u64, shape: &[usize]) -> Array<'static> {
    let n = shape.iter().product();
    let v = normals(seed, n).into_iter().map(f32::abs).collect();
    Array::owned(shape, v).expect("a census shape")
}

fn complex(seed: u64, shape: &[usize]) -> Array<'static> {
    let n: usize = shape.iter().product();
    let v = normals(seed, 2 * n);
    let z = v
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[re, im]| Complex::new(re, im))
        .collect();
    Array::owned(shape, z).expect("a census shape")
}

fn image(data: Array<'static>, domain: Domain) -> Entry<'static> {
    Entry::Image(Image::new(data, None, Kind::Scalar, domain).expect("a census image"))
}

/// The synthetic subject named `shape`.
pub fn subject(shape: &str) -> Result<Subject<'static>, String> {
    let mut e = match shape {
        "mc2d" => vec![
            (
                "input".into(),
                image(complex(1, &[16, 320, 320, 1]), Domain::Image),
            ),
            (
                "kspace".into(),
                image(complex(2, &[16, 320, 320, 1]), Domain::KSpace),
            ),
            (
                "target".into(),
                image(real(3, &[1, 320, 320, 1]), Domain::Image),
            ),
        ],
        "real2d" => vec![
            (
                "input".into(),
                image(real(4, &[1, 320, 320, 1]), Domain::Image),
            ),
            (
                "target".into(),
                image(real(5, &[1, 320, 320, 1]), Domain::Image),
            ),
        ],
        "vol3d" => vec![
            (
                "input".into(),
                image(real(6, &[1, 256, 256, 96]), Domain::Image),
            ),
            (
                "target".into(),
                image(real(7, &[1, 256, 256, 96]), Domain::Image),
            ),
        ],
        other => return Err(format!("no census shape {other:?} (shapes: {SHAPES:?})")),
    };
    e.push(("file_id".into(), Entry::Meta(Meta::Str("census".into()))));
    e.push(("slice_index".into(), Entry::Meta(Meta::Int(0))));
    Subject::new(e).map_err(|e| e.to_string())
}

fn image_bytes(s: &Subject<'_>) -> usize {
    s.images(false).iter().map(|(_, i)| i.data().nbytes()).sum()
}

fn ctx(threads: usize) -> StageCtx {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "census".into(),
    };
    StageCtx::new(Ok(key), 0, threads)
}

/// The stage of `row` built from `options`, with every option read.
pub fn build(row: &Row, options: &[(String, Meta)]) -> Result<Box<dyn Stage>, String> {
    let args = Args::new(row.build.spec, options).map_err(|r| format!("options: {r}"))?;
    let stage = (row.build.make)(&args).map_err(|r| format!("build: {r}"))?;
    args.finish().map_err(|r| format!("options: {r}"))?;
    Ok(stage)
}

fn quartiles(mut t: Vec<f64>) -> (f64, f64, f64) {
    t.sort_by(f64::total_cmp);
    let q = |p: f64| t[((t.len() - 1) as f64 * p).round() as usize];
    (q(0.5), t[0], q(0.75) - q(0.25))
}

fn panic_text(p: &Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_else(|| "a non-text payload".into())
}

/// Times `stage` on `template`: `warmup` untimed calls, then `reps` timed ones.
pub fn time(
    stage: &dyn Stage,
    template: &Subject<'static>,
    threads: usize,
    warmup: usize,
    reps: usize,
) -> Result<Measured, String> {
    let mut bytes_out = 0;
    let mut times = Vec::with_capacity(reps);
    for i in 0..warmup + reps.max(1) {
        let mut s = template.clone();
        let mut c = ctx(threads);
        let t = Instant::now();
        catch_unwind(AssertUnwindSafe(|| stage.apply(&mut s, &mut c)))
            .map_err(|p| format!("apply panicked: {}", panic_text(&p)))?
            .map_err(|e| format!("apply: {e}"))?;
        let dt = t.elapsed().as_secs_f64();
        if i >= warmup {
            times.push(dt);
        }
        bytes_out = image_bytes(&s);
    }
    let (median, min, iqr) = quartiles(times);
    Ok(Measured {
        median,
        min,
        iqr,
        bytes_in: image_bytes(template),
        bytes_out,
    })
}

/// Every row of the table, timed on each shape its fixture names (`real2d` when it names none);
/// a row without a fixture is built from no options, so its refusal names what it needs.
pub fn census(
    fixtures: &[(String, Fixture)],
    only: Option<&[String]>,
    threads: usize,
    warmup: usize,
    reps: usize,
) -> Vec<Timing> {
    let mut out = Vec::new();
    for row in STAGES {
        if only.is_some_and(|o| !o.iter().any(|k| k == row.name)) {
            continue;
        }
        let fx = fixtures
            .iter()
            .find(|(k, _)| k == row.name)
            .map(|(_, f)| f.clone())
            .unwrap_or_default();
        let shapes = if fx.shapes.is_empty() {
            vec!["real2d".to_owned()]
        } else {
            fx.shapes.clone()
        };
        let stage = build(row, &fx.options);
        for shape in shapes {
            let result = match (&stage, subject(&shape)) {
                (Err(e), _) => Err(e.clone()),
                (_, Err(e)) => Err(e),
                (Ok(st), Ok(s)) => time(st.as_ref(), &s, threads, warmup, reps),
            };
            out.push(Timing {
                kind: row.name,
                shape,
                result,
            });
        }
    }
    out
}

#[cfg(test)]
#[path = "census_tests.rs"]
mod tests;
