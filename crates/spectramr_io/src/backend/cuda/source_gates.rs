//! Gates over the device sources on disk (`backend/cuda/**/*.cu`), each with a planted
//! violation. A complex magnitude on the device goes through `hypot_cr` (`runtime/hypot.cu`, the
//! host's `exact::hypotf`) and e^y through `exp_f32` (`runtime/powpos.cu`); CUDA's `hypotf` and
//! `expf` are not correctly rounded, so a call to either anywhere else is a value the host does
//! not produce.

use std::path::{Path, PathBuf};

/// Each native function and the one file prefix (the wrapper's own) that may call it.
const NATIVE: [(&str, &str); 2] = [("hypotf", "runtime/hypot"), ("expf", "runtime/powpos")];

/// The 1-based lines of `src` that call `name(`, comments removed.
fn native_lines(src: &str, name: &str) -> Vec<usize> {
    let mut hits = Vec::new();
    let mut block = false;
    for (n, raw) in src.lines().enumerate() {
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
        let calls = code.match_indices(name).any(|(i, _)| {
            let before = code[..i].chars().next_back();
            let ident = before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            !ident && code[i + name.len()..].trim_start().starts_with('(')
        });
        if calls {
            hits.push(n + 1);
        }
    }
    hits
}

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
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
    }
    bad
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/cuda")
}

#[test]
fn no_device_source_calls_a_native_hypotf_or_expf() {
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
    let dir = std::env::temp_dir().join(format!("l9c_gate_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("runtime")).expect("plant dir");
    std::fs::write(dir.join("runtime/hypot.cu"), "float v = hypotf(a, b);\n").expect("plant");
    std::fs::write(dir.join("runtime/powpos.cu"), "float v = expf(a);\n").expect("plant");
    let k = "x\n  y = hypotf(p.x, p.y);\n  z = expf(y);\n";
    std::fs::write(dir.join("k.cu"), k).expect("plant");
    let got = violations(&dir);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(
        got,
        vec!["k.cu:2 hypotf".to_owned(), "k.cu:3 expf".to_owned()]
    );
}
