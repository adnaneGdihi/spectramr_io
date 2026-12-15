//! Every NVRTC module the crate builds compiles for sm_60 (P100) and sm_70 (V100) under the
//! runtime's flags. NVRTC needs no device, so a compile error fails here, in the CPU lane,
//! instead of when the first GPU job loads the module. NVRTC is found at `SPECTRAMR_NVRTC`, else
//! in the active venv's `nvidia/cuda_nvrtc/lib`; a missing library fails the test.

use super::runtime::libs::Nvrtc;
use super::runtime::rt::{FLAGS, Module, compile};
use std::path::PathBuf;

fn nvrtc() -> Nvrtc {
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
    Nvrtc::open(&path).unwrap_or_else(|e| panic!("{e}"))
}

fn modules() -> [&'static Module; 18] {
    [
        &super::status::STATUS,
        &super::degrade::MODULE,
        &super::degrade::phys::PHYS,
        &super::subject::sim::MODULE,
        &super::transforms::MODULE,
        &super::transforms::lanec::MODULE,
        &super::subject::MODULE,
        &super::subject::coils::MODULE,
        &super::subject::foreground::MODULE,
        &super::nufft::MODULE,
        &super::area::MODULE,
        &super::interp::MODULE,
        &super::power_iter::MODULE,
        &super::masks::MODULE,
        &super::masks::rep2d::MODULE,
        &super::traj::MODULE,
        &super::masks::family::MODULE,
        &super::masks::budget::MODULE,
    ]
}

#[test]
fn every_module_compiles_for_the_p100_and_the_v100() {
    let f = nvrtc();
    for m in modules() {
        for arch in [(6, 0), (7, 0)] {
            if let Err(e) = compile(&f, m, arch, &FLAGS) {
                panic!("{} for sm_{}{}: {e}", m.name, arch.0, arch.1);
            }
        }
    }
}

#[test]
fn an_int128_source_without_the_flag_goes_red() {
    let f = nvrtc();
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
                modules().iter().any(|m| m.source.contains(text.as_str())),
                "{} is in no module the gate compiles",
                path.display()
            );
        }
    }
}
