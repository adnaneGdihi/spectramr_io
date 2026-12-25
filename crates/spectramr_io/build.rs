//! The opt-in `mkl` feature only: find `libmkl_rt` under `MKLROOT` (module `intel-oneapi/2025.1.0`)
//! and bake its path into the crate. `kernels/mkl` opens it at run time, so a library missing on the
//! node raises `NativeMklUnavailable` instead of failing the whole import. The default build does
//! nothing here.

use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MKLROOT");
    if std::env::var_os("CARGO_FEATURE_MKL").is_none() {
        return;
    }
    let target = |k| std::env::var(k).unwrap_or_default();
    if target("CARGO_CFG_TARGET_ARCH") != "x86_64" || target("CARGO_CFG_TARGET_OS") != "linux" {
        panic!("feature `mkl` is built for x86_64 Linux only");
    }
    let root = std::env::var("MKLROOT").unwrap_or_default();
    if root.is_empty() {
        panic!("feature `mkl`: MKLROOT is unset; run `module load intel-oneapi/2025.1.0` first");
    }
    let lib = ["lib/intel64", "lib"]
        .iter()
        .map(|d| Path::new(&root).join(d))
        .find(|d| d.join("libmkl_rt.so.2").is_file())
        .unwrap_or_else(|| panic!("feature `mkl`: no libmkl_rt.so.2 under {root}/lib"));
    for layer in [
        "libmkl_sequential.so.2",
        "libmkl_core.so.2",
        "libmkl_intel_lp64.so.2",
    ] {
        if !lib.join(layer).is_file() {
            panic!("feature `mkl`: {} lacks {layer}", lib.display());
        }
    }
    println!(
        "cargo:rustc-env=SPECTRAMR_MKL_RT_BUILD={}",
        lib.join("libmkl_rt.so.2").display()
    );
    // A soname given as `SPECTRAMR_MKL_RT` resolves against the build's MKL first.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
