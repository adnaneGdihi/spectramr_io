//! Gates over the device sources on disk (`backend/cuda/**/*.cu`), each with a planted
//! violation. A complex magnitude on the device goes through `hypot_cr` (`runtime/hypot.cu`, the
//! host's `exact::hypotf`); CUDA's `hypotf` is not correctly rounded, so a call to it anywhere
//! else is a value the host does not produce.

use std::path::{Path, PathBuf};

/// The files that may call the native `hypotf`: the correctly rounded wrappers themselves.
fn exempt(rel: &str) -> bool {
    rel.starts_with("runtime/hypot") && rel.ends_with(".cu")
}

/// The 1-based lines of `src` that call `hypotf(`, comments removed.
fn native_hypot_lines(src: &str) -> Vec<usize> {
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
        let calls = code.match_indices("hypotf").any(|(i, _)| {
            let before = code[..i].chars().next_back();
            let ident = before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            !ident && code[i + 6..].trim_start().starts_with('(')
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
        if exempt(&rel) {
            continue;
        }
        let src = std::fs::read_to_string(&f).expect("read a device source");
        bad.extend(
            native_hypot_lines(&src)
                .into_iter()
                .map(|n| format!("{rel}:{n}")),
        );
    }
    bad
}

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/cuda")
}

#[test]
fn no_device_source_calls_the_native_hypotf() {
    let bad = violations(&root());
    assert!(
        bad.is_empty(),
        "native hypotf outside runtime/hypot*.cu: {bad:?}"
    );
}

#[test]
fn a_planted_native_hypotf_goes_red_and_comments_do_not() {
    let planted = "// hypotf(a, b) in a comment\n/* hypotf(x) */ float m = hypotf (a, b);\n";
    assert_eq!(native_hypot_lines(planted), vec![2]);
    assert!(native_hypot_lines("float m = hypot_cr(a, b); // not hypotf(a, b)\n").is_empty());
    assert!(native_hypot_lines("float m = my_hypotf(a, b);\n").is_empty());
    let dir = std::env::temp_dir().join(format!("l9c_gate_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("runtime")).expect("plant dir");
    std::fs::write(dir.join("runtime/hypot.cu"), "float v = hypotf(a, b);\n").expect("plant");
    std::fs::write(dir.join("k.cu"), "x\n  y = hypotf(p.x, p.y);\n").expect("plant");
    let got = violations(&dir);
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(got, vec!["k.cu:2".to_owned()]);
}
