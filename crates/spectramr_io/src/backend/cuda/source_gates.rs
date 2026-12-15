//! Gates over the device sources on disk (`backend/cuda/**/*.cu`), each with a planted
//! violation. A complex magnitude on the device goes through `hypot_cr` (`runtime/hypot.cu`, the
//! host's `exact::hypotf`) and e^y through `exp_f32` (`runtime/powpos.cu`); CUDA's `hypotf` and
//! `expf` are not correctly rounded, so a call to either anywhere else is a value the host does
//! not produce. CUDA's `acosf` is allowed only in `runtime/acos.cu`, where the 2026-12-12 ruling
//! accepts its ulp bound for DoubleAngleB1.

use std::path::{Path, PathBuf};

/// Each native function and the one file prefix (the wrapper's own) that may call it.
const NATIVE: [(&str, &str); 3] = [
    ("hypotf", "runtime/hypot"),
    ("expf", "runtime/powpos"),
    ("acosf", "runtime/acos"),
];

/// Natively rounded trigonometry, refused under the one prefix whose kernels must be the host's
/// bits (`traj/`: `rt_sincos` is the host's `sincos_f32`); the degrade kernels predate the rule.
const SCOPED: [(&str, [&str; 8]); 1] = [(
    "traj/",
    [
        "sinf", "cosf", "sincosf", "sin", "cos", "sincos", "__sinf", "__cosf",
    ],
)];

/// Host math macros NVRTC does not define (no `math.h`): a kernel spells them through
/// `runtime/fconst.cuh`, so a bare one fails only at the module's first compile.
const BARE: [&str; 3] = ["INFINITY", "NAN", "HUGE_VAL"];

/// `src`'s lines with comments removed.
fn code_lines(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut block = false;
    for raw in src.lines() {
        let mut code = String::new();
        let mut rest = raw;
        loop {
            if block {
                match rest.find("*/") {
                    Some(e) => (block, rest) = (false, &rest[e + 2..]),
                    None => break,
                }
            } else {
                let (lc, bc) = (rest.find("//"), rest.find("/*"));
                match (lc, bc) {
                    (Some(l), b) if b.is_none_or(|b| l < b) => {
                        code.push_str(&rest[..l]);
                        break;
                    }
                    (_, Some(b)) => {
                        code.push_str(&rest[..b]);
                        (block, rest) = (true, &rest[b + 2..]);
                    }
                    _ => {
                        code.push_str(rest);
                        break;
                    }
                }
            }
        }
        out.push(code);
    }
    out
}

/// Whether `code` holds `name` as a whole identifier, followed by `(` when `call`.
pub(super) fn names(code: &str, name: &str, call: bool) -> bool {
    let ident = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    code.match_indices(name).any(|(i, _)| {
        let after = &code[i + name.len()..];
        !ident(code[..i].chars().next_back())
            && if call {
                after.trim_start().starts_with('(')
            } else {
                !ident(after.chars().next())
            }
    })
}

/// The 1-based lines of `src` that name `name` (a call to it when `call`), comments removed.
pub(super) fn lines_naming(src: &str, name: &str, call: bool) -> Vec<usize> {
    let code = code_lines(src);
    (code.iter().enumerate())
        .filter(|(_, c)| names(c, name, call))
        .map(|(n, _)| n + 1)
        .collect()
}

fn native_lines(src: &str, name: &str) -> Vec<usize> {
    lines_naming(src, name, true)
}

pub(super) fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir)
        .expect("read the device source tree")
        .flatten()
    {
        let p = e.path();
        if p.is_dir() {
            sources(&p, out);
        } else if p.extension().is_some_and(|x| x == "cu" || x == "cuh") {
            out.push(p);
        }
    }
}

fn violations(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    sources(root, &mut files);
    files.sort();
    let mut bad = Vec::new();
    for f in files {
        let rel = f
            .strip_prefix(root)
            .unwrap_or(&f)
            .to_string_lossy()
            .replace('\\', "/");
        let src = std::fs::read_to_string(&f).expect("read a device source");
        for (name, owner) in NATIVE {
            if !rel.starts_with(owner) {
                let at = native_lines(&src, name).into_iter();
                bad.extend(at.map(|n| format!("{rel}:{n} {name}")));
            }
        }
        for (prefix, banned) in SCOPED {
            if rel.starts_with(prefix) {
                for name in banned {
                    let at = native_lines(&src, name).into_iter();
                    bad.extend(at.map(|n| format!("{rel}:{n} {name}")));
                }
            }
        }
        for name in BARE {
            bad.extend(
                lines_naming(&src, name, false)
                    .into_iter()
                    .map(|n| format!("{rel}:{n} {name}")),
            );
        }
    }
    bad
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/cuda")
}

#[test]
fn no_device_source_calls_a_native_hypotf_or_expf_or_names_a_bare_constant() {
    let bad = violations(&root());
    assert!(
        bad.is_empty(),
        "native calls outside their wrapper: {bad:?}"
    );
}

#[test]
fn planted_native_calls_go_red_and_comments_do_not() {
    let planted = "// hypotf(a, b) in a comment\n/* hypotf(x) */ float m = hypotf (a, b);\n";
    assert_eq!(native_lines(planted, "hypotf"), vec![2]);
    let ok = "float m = hypot_cr(a, b); // not hypotf(a, b)\n";
    assert!(native_lines(ok, "hypotf").is_empty());
    assert!(native_lines("float m = my_hypotf(a, b);\n", "hypotf").is_empty());
    assert_eq!(native_lines("x\ny = expf(-t);\n", "expf"), vec![2]);
    assert!(native_lines("y = exp_f32(-t) + __expf2(t);\n", "expf").is_empty());
    assert_eq!(
        native_lines("a = rt_acosf(q);\nb = acosf(q);\n", "acosf"),
        vec![2]
    );
    let consts = "a = NAN;\nb = (R)HUGE_VAL;\nc = NANO + MY_NAN; // NAN\nd = INFINITY_X;\n";
    let hits: Vec<_> = BARE
        .iter()
        .map(|n| lines_naming(consts, n, false))
        .collect();
    assert_eq!(hits, vec![vec![], vec![1], vec![2]]);
    let dir = std::env::temp_dir().join(format!("l9c_gate_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("runtime")).expect("plant dir");
    std::fs::write(dir.join("runtime/hypot.cu"), "float v = hypotf(a, b);\n").expect("plant");
    std::fs::write(dir.join("runtime/powpos.cu"), "float v = expf(a);\n").expect("plant");
    std::fs::write(dir.join("runtime/acos.cu"), "float v = acosf(a);\n").expect("plant");
    let k = "x\n  y = hypotf(p.x, p.y);\n  z = expf(y);\n  w = -INFINITY; // NAN\n  q = RT_NAN_F;\n  r = acosf(q);\n";
    std::fs::write(dir.join("k.cu"), k).expect("plant");
    let got = violations(&dir);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        got,
        [
            "k.cu:2 hypotf",
            "k.cu:3 expf",
            "k.cu:6 acosf",
            "k.cu:4 INFINITY"
        ]
        .map(str::to_owned)
        .to_vec()
    );
}

#[test]
fn a_native_sin_or_cos_in_the_trajectory_builder_goes_red() {
    let dir = std::env::temp_dir().join(format!("m7_gate_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("traj")).expect("plant dir");
    let k = "a = rt_sincos(x, &s, &c);\nb = sinf(x); // cosf(x)\nc = __cosf(x);\nd = sincosf(x, &s, &c);\ne = sin(x);\n";
    std::fs::write(dir.join("traj/k.cu"), k).expect("plant");
    std::fs::write(dir.join("k.cu"), "b = sinf(x);\n").expect("plant");
    let got = violations(&dir);
    std::fs::remove_dir_all(&dir).ok();
    let want = [
        "traj/k.cu:2 sinf",
        "traj/k.cu:4 sincosf",
        "traj/k.cu:5 sin",
        "traj/k.cu:3 __cosf",
    ];
    let mut got = got;
    got.sort();
    let mut want = want.map(str::to_owned).to_vec();
    want.sort();
    assert_eq!(got, want);
}

#[test]
fn the_shipped_trajectory_sources_hold_no_native_trig() {
    let bad: Vec<_> = violations(&root())
        .into_iter()
        .filter(|v| v.starts_with("traj/"))
        .collect();
    assert!(bad.is_empty(), "{bad:?}");
}
