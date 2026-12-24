//! Every NVRTC module the crate builds compiles for sm_60 (P100) and sm_70 (V100) under the
//! runtime's flags. NVRTC needs no device, so a compile error fails here, in the CPU lane,
//! instead of when the first GPU job loads the module. NVRTC is found at `SPECTRAMR_NVRTC`, else
//! in the active venv's `nvidia/cuda_nvrtc/lib`; a missing library fails the test. The compiled
//! modules are also held to the digests of `cubins.txt` (`cubin_table.rs`).

use super::cubin_table::{PATH, RECORD, Rows, key, problems, recorded};
use super::runtime::cubin_cache::{cached, nvrtc_id};
use super::runtime::libs::Nvrtc;
use super::runtime::rt::{FLAGS, Module, compile};
use crate::core::sha256::sha256_hex;
use std::path::PathBuf;

#[path = "cubin_table_tests.rs"]
mod cubin_table_tests;

/// NVRTC and its build (`nvrtc_id`).
fn nvrtc() -> (Nvrtc, String) {
    let path = std::env::var_os("SPECTRAMR_NVRTC")
        .map(PathBuf::from)
        .or_else(|| {
            let venv = PathBuf::from(std::env::var_os("VIRTUAL_ENV")?);
            let lib = std::fs::read_dir(venv.join("lib")).ok()?;
            lib.flatten()
                .map(|d| {
                    d.path()
                        .join("site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
                })
                .find(|p| p.is_file())
        })
        .expect("set SPECTRAMR_NVRTC (or activate a venv with nvidia-cuda-nvrtc) for this gate");
    let f = Nvrtc::open(&path).unwrap_or_else(|e| panic!("{e}"));
    let id = nvrtc_id(&path, &f).unwrap();
    (f, id)
}

#[test]
fn every_module_compiles_for_the_p100_and_the_v100() {
    let (f, id) = nvrtc();
    let mut built = Rows::new();
    for m in super::modules() {
        for arch in [(6, 0), (7, 0)] {
            let bin = compile(&f, m, arch, &FLAGS)
                .unwrap_or_else(|e| panic!("{} for sm_{}{}: {e}", m.name, arch.0, arch.1));
            let old = built.insert(key(&id, arch, m.name), sha256_hex(&bin));
            assert!(old.is_none(), "two modules are named {}", m.name);
        }
    }
    // The diagnostic build compiles other kernels on purpose.
    if cfg!(feature = "ec-profile") {
        return;
    }
    let table = std::fs::read_to_string(PATH).unwrap_or_default();
    if std::env::var_os("SPECTRAMR_BLESS").is_some() {
        std::fs::write(PATH, recorded(&table, &id, &built)).unwrap();
        return;
    }
    let found = problems(&table, &id, &built);
    assert!(
        found.is_empty(),
        "the compiled kernels are not those of {PATH}:\n{}\nif the change is intended: {RECORD}",
        found.join("\n")
    );
}

#[test]
fn an_int128_source_without_the_flag_goes_red() {
    let (f, _) = nvrtc();
    let planted = Module {
        name: "planted_int128",
        source: "typedef unsigned __int128 u128;\n\
                 extern \"C\" __global__ void k(unsigned long long* o) { u128 v = o[0]; o[0] = (unsigned long long)(v * v >> 64); }\n",
        kernels: &["k"],
    };
    let without: Vec<_> = FLAGS
        .iter()
        .copied()
        .filter(|f| f.to_bytes() != b"--device-int128")
        .collect();
    let e = compile(&f, &planted, (6, 0), &without)
        .unwrap_err()
        .to_string();
    assert!(e.contains("planted_int128"), "{e}");
    compile(&f, &planted, (6, 0), &FLAGS).unwrap();
}

#[test]
fn the_kernel_cache_reads_back_repairs_and_never_mixes_builds() {
    let (f, _) = nvrtc();
    let dir = std::env::temp_dir().join(format!("spectramr_cubins_{}", std::process::id()));
    let of = |source| Module {
        name: "cache_probe",
        source,
        kernels: &["k"],
    };
    let one = of("extern \"C\" __global__ void k(int* o) { o[0] = 1; }\n");
    let two = of("extern \"C\" __global__ void k(int* o) { o[0] = 2; }\n");
    let get = |id, m: &Module, arch| cached(&dir, (&f, id), m, arch, &FLAGS).unwrap();
    let files = || -> Vec<PathBuf> {
        let d = std::fs::read_dir(&dir).unwrap();
        d.map(|e| e.unwrap().path()).collect()
    };
    let (bin, read) = get("a", &one, (6, 0));
    assert!(!read && bin == compile(&f, &one, (6, 0), &FLAGS).unwrap());
    assert_eq!(get("a", &one, (6, 0)), (bin.clone(), true));

    let file = files().remove(0);
    let whole = std::fs::read(&file).unwrap();
    let mut flipped = whole.clone();
    *flipped.last_mut().unwrap() ^= 1;
    for damaged in [&whole[..whole.len() - 1], &whole[..10], &[], &flipped] {
        std::fs::write(&file, damaged).unwrap();
        assert_eq!(get("a", &one, (6, 0)), (bin.clone(), false));
        assert_eq!(std::fs::read(&file).unwrap(), whole);
    }

    for (id, m, arch) in [
        ("b", &one, (6, 0)),
        ("a", &two, (6, 0)),
        ("a", &one, (7, 0)),
    ] {
        assert!(!get(id, m, arch).1, "{id} {arch:?}");
    }
    let without = cached(&dir, (&f, "a"), &one, (6, 0), &FLAGS[..4]).unwrap();
    assert!(!without.1);
    assert_eq!(files().len(), 5);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A shared device source under `runtime/` is compiled by the gate only through a module that
/// includes it, so each one must be part of some module's source.
#[test]
fn every_runtime_source_is_in_a_compiled_module() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/cuda/runtime");
    for entry in std::fs::read_dir(&dir).unwrap().flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "cu") {
            let text = std::fs::read_to_string(&path).unwrap();
            assert!(
                super::modules()
                    .iter()
                    .any(|m| m.source.contains(text.as_str())),
                "{} is in no module the gate compiles",
                path.display()
            );
        }
    }
}

/// The `static NAME: Module` items of `src`; the `ec-profile` twin of a feature-gated static is
/// the same module and is not counted twice.
fn module_statics(src: &str) -> usize {
    let mut prev = "";
    let mut n = 0;
    for line in src.lines() {
        let t = line.trim_start();
        let item = t.contains("static ") && t.contains(": Module =") && !t.starts_with("//");
        if item && !prev.contains("feature = \"ec-profile\")]") {
            n += 1;
        }
        if !t.starts_with("///") {
            prev = t;
        }
    }
    n
}

fn sources(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            sources(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs")
            && !p
                .file_name()
                .is_some_and(|n| n.to_string_lossy().ends_with("tests.rs"))
        {
            out.push(p);
        }
    }
}

#[test]
fn every_module_static_is_in_the_compile_list() {
    let mut files = Vec::new();
    sources(
        &PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/backend/cuda"),
        &mut files,
    );
    let found: usize = files
        .iter()
        .map(|p| module_statics(&std::fs::read_to_string(p).unwrap()))
        .sum();
    assert_eq!(
        found,
        super::modules().len(),
        "a `static ..: Module` was added or removed without updating MODULES"
    );
}

#[test]
fn a_planted_unlisted_module_static_is_counted() {
    let one = "pub(crate) static MODULE: Module = Module {\n};\n";
    assert_eq!(module_statics(one), 1);
    assert_eq!(module_statics(&format!("{one}{one}")), 2);
    let twin = "#[cfg(not(feature = \"ec-profile\"))]\nstatic A: Module = x;\n/// d\n#[cfg(feature = \"ec-profile\")]\nstatic A: Module = y;\n";
    assert_eq!(module_statics(twin), 1);
    assert_eq!(module_statics("// static A: Module = x;\n"), 0);
}
