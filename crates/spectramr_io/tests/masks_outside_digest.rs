//! M1 characterization of the mask builders that live outside `masks/` and that Python cannot
//! reach as a mask: `masks::generator`, `loader_mask::LoaderMask` and the
//! `meta_task` schedule. Each case is a sha256 of the mask bytes (plus shape, dtype, bins), held
//! against the `rust` section of `tests/goldens/masks_outside_digest.json`.
//!
//! `MASKS_OUTSIDE_RECORD=<file>` writes the cases as `id<TAB>value` lines instead of comparing;
//! `tests/goldens/gen_masks_outside_digest.py` merges that file into the golden. M2 repoints the
//! three `use` lines of the builders it moves and must leave every digest unchanged.

use spectramr_io::core::error::Error;
use spectramr_io::masks::family_draw::free_count;
use spectramr_io::masks::generator::generate;
use spectramr_io::masks::loader::Pattern;
use spectramr_io::masks::points::linear;
use spectramr_io::masks::rep::Mode;
use spectramr_io::masks::sle::sle_budget;
use spectramr_io::rng::Stream;
use spectramr_io::rng::torch_perm::torch_randperm;
use spectramr_io::transforms::project::loader_mask::LoaderMask;
use spectramr_io::transforms::project::meta_task::{
    CENTER_FRACTION, PERM_SEED, fraction, timestep,
};
use spectramr_io::transforms::project::rep_draw::{Draw, Pattern as RepPattern};
use std::panic::{AssertUnwindSafe, catch_unwind};

mod common;
use common::sha256;

type Cases = Vec<(String, String)>;

fn mask_value(mask: &[u8], h: usize, w: usize) -> String {
    let ones = mask.iter().filter(|&&v| v != 0).count();
    format!("{h}x{w} uint8 ones={ones} sha256={}", sha256(mask))
}

fn error_value(e: &Error) -> String {
    let dbg = format!("{e:?}");
    let variant = dbg.split('(').next().unwrap_or("");
    format!(
        "error {variant} sha256={}",
        sha256(e.to_string().as_bytes())
    )
}

/// One case: the closure's value, its error, or its panic, each as one line.
fn case(out: &mut Cases, id: String, f: impl FnOnce() -> Result<String, Error>) {
    let value = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => error_value(&e),
        Err(_) => "panic".to_string(),
    };
    out.push((id, value));
}

const KINDS: [&str; 10] = [
    "uniform_cartesian",
    "cartesian_lines",
    "equispaced",
    "gaussian",
    "variable_density",
    "random",
    "cartesian_peripheral",
    "radial",
    "spiral",
    "sle_kappa",
];
/// Kinds that draw; the others ignore the stream.
const DRAWN: [&str; 6] = [
    "uniform_cartesian",
    "cartesian_lines",
    "gaussian",
    "variable_density",
    "random",
    "sle_kappa",
];

fn mask_gen_cases(out: &mut Cases) {
    let shapes = [(16, 16), (17, 13), (32, 24), (25, 40)];
    for kind in KINDS.iter().filter(|k| **k != "sle_kappa") {
        let seeds: &[u64] = if DRAWN.contains(kind) {
            &[42, 7]
        } else {
            &[42]
        };
        for &(h, w) in &shapes {
            for r in [2.0, 3.5, 6.0] {
                for cf in [0.08, 0.15] {
                    for &seed in seeds {
                        let id = format!("mask_gen/{kind}/{h}x{w}/r{r}/cf{cf}/s{seed}");
                        case(out, id, || {
                            let m = generate(kind, h, w, r, cf, &Stream::from_owner_seed(seed))?;
                            Ok(mask_value(&m, h, w))
                        });
                    }
                }
            }
        }
        for &(h, w) in &shapes[..2] {
            for r in [1.0, 40.0] {
                let id = format!("mask_gen/{kind}/{h}x{w}/r{r}/cf0.08/s42");
                case(out, id, || {
                    let m = generate(kind, h, w, r, 0.08, &Stream::from_owner_seed(42))?;
                    Ok(mask_value(&m, h, w))
                });
            }
        }
    }
    for &(h, w) in &shapes[..2] {
        for (r, seed) in [(2.0, 42), (4.0, 42), (4.0, 7)] {
            let id = format!("mask_gen/sle_kappa/{h}x{w}/r{r}/cf0.08/s{seed}");
            case(out, id, || {
                let m = generate("sle_kappa", h, w, r, 0.08, &Stream::from_owner_seed(seed))?;
                Ok(mask_value(&m, h, w))
            });
        }
    }
    case(out, "mask_gen/unknown_kind".into(), || {
        generate("bogus", 8, 8, 2.0, 0.1, &Stream::from_owner_seed(42))
            .map(|m| mask_value(&m, 8, 8))
    });
    case(out, "mask_gen/empty_plane".into(), || {
        generate("equispaced", 0, 8, 2.0, 0.1, &Stream::from_owner_seed(42))
            .map(|m| mask_value(&m, 0, 8))
    });
}

fn sle_budget_cases(out: &mut Cases) {
    for (h, w) in [(16, 16), (17, 13), (24, 20)] {
        let mut band = vec![1u8; h * w];
        (h / 2 - 2..h / 2 + 2).for_each(|r| band[r * w..(r + 1) * w].fill(0));
        for (tag, n_points) in [("quarter", h * w / 4), ("half", h * w / 2)] {
            for (allowed_tag, allowed) in [("free", None), ("outside_band", Some(&band[..]))] {
                for seed in [42u64, 3] {
                    let id = format!("sle_budget/{h}x{w}/{tag}/{allowed_tag}/s{seed}");
                    case(out, id, || {
                        let (m, shots) =
                            sle_budget(h, w, n_points, allowed, &Stream::from_owner_seed(seed))?;
                        Ok(format!("{} shots={shots}", mask_value(&m, h, w)))
                    });
                }
            }
        }
    }
}

fn loader_cases(out: &mut Cases) {
    let patterns = [Pattern::Uniform, Pattern::Density, Pattern::Sle];
    let knobs = [(2.0, 0.08), (4.0, 0.1), (3.0, 0.25), (0.5, 0.1)];
    for pattern in patterns {
        let shapes: &[(usize, usize)] = if pattern == Pattern::Sle {
            &[(16, 12), (17, 13)]
        } else {
            &[(16, 12), (17, 13), (32, 24)]
        };
        for rows in [true, false] {
            for &(n1, n2) in shapes {
                for &(r, cf) in &knobs {
                    for seed in [0u64, 7] {
                        let name = pattern.name();
                        let id = format!("loader/{name}/rows{rows}/{n1}x{n2}/r{r}/cf{cf}/s{seed}");
                        case(out, id, || {
                            let b = LoaderMask::new(r, cf, rows, pattern, seed).get(n1, n2)?;
                            assert!(b.mask.iter().all(|&v| v == 0.0 || v == 1.0));
                            let bytes: Vec<u8> = b.mask.iter().map(|&v| v as u8).collect();
                            Ok(format!(
                                "{} realised={:016x} shots={}",
                                mask_value(&bytes, n1, n2),
                                b.realised.to_bits(),
                                b.shots
                            ))
                        });
                    }
                }
            }
        }
    }
}

fn meta_task_cases(out: &mut Cases) {
    let accelerations = [
        -5.0, 0.0, 1.0, 1.5, 2.0, 3.5, 8.0, 20.0, 63.0, 64.0, 65.0, 100.0,
    ];
    for r in accelerations {
        let step = timestep(r);
        out.push((
            format!("meta_task/schedule/r{r}"),
            format!("step={step} fraction={:016x}", fraction(step).to_bits()),
        ));
    }
    for (h, w) in [(16, 16), (17, 13), (32, 24), (25, 40), (8, 64)] {
        for r in [1.0, 2.0, 4.0, 8.0, 20.0, 64.0] {
            case(out, format!("meta_task/mask/{h}x{w}/r{r}"), || {
                let perm = torch_randperm(PERM_SEED, free_count(h, w, CENTER_FRACTION)?)?;
                let mut m = vec![0u8; h * w];
                linear(h, w, CENTER_FRACTION, fraction(timestep(r)), &perm, &mut m)?;
                Ok(mask_value(&m, h, w))
            });
        }
    }
}

fn rep_draw_cases(out: &mut Cases) {
    let modes = [
        ("independent", Mode::Independent),
        ("same", Mode::Same),
        ("full_target", Mode::FullTarget),
        ("complementary", Mode::Complementary),
    ];
    let patterns = [
        ("cartesian_1d", RepPattern::Lines),
        ("poisson_disk", RepPattern::Poisson),
        ("radial", RepPattern::Radial),
        ("spiral", RepPattern::Spiral),
    ];
    for (name, pattern) in patterns {
        for (mode_name, mode) in modes {
            for (h, w) in [(16, 24), (17, 25)] {
                for (r, cf) in [(2.5, 0.08), (4.0, 0.1), (6.0, 0.05)] {
                    let id = format!("rep_draw/{name}/{mode_name}/{h}x{w}/r{r}/cf{cf}");
                    case(out, id, || {
                        let d = Draw {
                            pattern,
                            name,
                            acceleration: r,
                            center_fraction: cf,
                            mode,
                            seed: 5,
                            file_id: "scan_01",
                            given: None,
                        };
                        let support = vec![1u8; w];
                        let (m1, m2) = if pattern == RepPattern::Lines {
                            d.lines(&support, 3)?
                        } else {
                            let (m1, m2, _) = d.grid(&support, h, 3)?;
                            (m1, m2)
                        };
                        let rows = m1.len() / w;
                        Ok(format!(
                            "m1 {} m2 {}",
                            mask_value(&m1, rows, w),
                            mask_value(&m2, rows, w)
                        ))
                    });
                }
            }
        }
    }
}

fn all_cases() -> Cases {
    let mut out = Vec::new();
    mask_gen_cases(&mut out);
    sle_budget_cases(&mut out);
    loader_cases(&mut out);
    meta_task_cases(&mut out);
    rep_draw_cases(&mut out);
    out
}

/// The `rust` section of the golden: `"id": "value"` lines between `"rust": {` and its `}`.
fn golden() -> Cases {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/goldens/masks_outside_digest.json"
    );
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut lines = text
        .lines()
        .map(str::trim)
        .skip_while(|l| !l.starts_with("\"rust\": {"));
    lines.next();
    lines
        .take_while(|l| !l.starts_with('}'))
        .map(|l| {
            let (id, value) = l.split_once("\": \"").expect("a golden line");
            (
                id.trim_start_matches('"').to_string(),
                value
                    .trim_end_matches(',')
                    .trim_end_matches('"')
                    .to_string(),
            )
        })
        .collect()
}

#[test]
fn the_builders_outside_masks_reproduce_their_digests() {
    let got = all_cases();
    if let Ok(path) = std::env::var("MASKS_OUTSIDE_RECORD") {
        let body: String = got.iter().map(|(k, v)| format!("{k}\t{v}\n")).collect();
        std::fs::write(path, body).expect("record");
        return;
    }
    let want = golden();
    let ids = |c: &Cases| c.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&got), ids(&want), "the case lists differ");
    let bad: Vec<String> = got
        .iter()
        .zip(&want)
        .filter(|(g, w)| g.1 != w.1)
        .map(|(g, w)| format!("{}\n  got  {}\n  want {}", g.0, g.1, w.1))
        .collect();
    assert!(
        bad.is_empty(),
        "{} digests moved:\n{}",
        bad.len(),
        bad.join("\n")
    );
}
