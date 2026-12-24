//! Device draws against the host's, bitwise per (seed, index). Each test skips when the machine
//! has no GPU; with one, a missing cuFFT or NVRTC library (`SPECTRAMR_CUFFT`, `SPECTRAMR_NVRTC`,
//! else the active venv's `nvidia` wheels) fails the test.

use super::{below, keys, launch, perm};
use crate::backend::cuda::runtime::{driver::driver, libs, rt::Launch};
use crate::rng::Stream;
use cudarc::driver::{result as drv, sys};
use std::path::PathBuf;

fn wheel_lib(var: &str, pkg: &str, stem: &str) -> PathBuf {
    if let Some(p) = std::env::var_os(var) {
        return PathBuf::from(p);
    }
    let venv = PathBuf::from(std::env::var_os("VIRTUAL_ENV").expect("set VIRTUAL_ENV or the path"));
    std::fs::read_dir(venv.join("lib"))
        .expect("venv lib")
        .flatten()
        .flat_map(|d| {
            std::fs::read_dir(d.path().join("site-packages/nvidia").join(pkg).join("lib"))
        })
        .flatten()
        .flatten()
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with(stem))
        })
        .unwrap_or_else(|| panic!("no {stem} under the venv; set {var}"))
}

/// A launch on device 0, or None (the test skips) when there is no GPU.
pub(super) fn gpu() -> Option<Launch> {
    #[cfg(feature = "hip")]
    if crate::backend::hip::opened_for_tests() {
        return Some(launch(0, 0).unwrap());
    }
    // SAFETY: probing loads the driver library by name and calls nothing in it.
    if !unsafe { sys::is_culib_present() } || drv::init().is_err() {
        return None;
    }
    if drv::device::get_count().ok()? == 0 {
        return None;
    }
    let cufft = wheel_lib("SPECTRAMR_CUFFT", "cufft", "libcufft.so");
    let nvrtc = wheel_lib("SPECTRAMR_NVRTC", "cuda_nvrtc", "libnvrtc.so");
    libs::init(&cufft, &nvrtc).unwrap();
    Some(launch(0, 0).unwrap())
}

/// A device buffer holding `v`.
pub(super) fn up<T: Copy>(l: &Launch, v: &[T]) -> u64 {
    let p = buf(std::mem::size_of_val(v));
    l.upload(p, v).unwrap();
    p
}

pub(super) fn buf(bytes: usize) -> u64 {
    // Freed by process exit.
    driver().allocate(bytes.max(8)).unwrap()
}

const SEEDS: [u64; 6] = [0, 1, 0xDEAD_BEEF_1234_5678, u64::MAX, 42, 1 << 40];

fn chains(batch: usize) -> (Vec<u64>, Vec<u64>) {
    let s = (0..batch)
        .map(|b| SEEDS[b % SEEDS.len()] ^ (b as u64 / 7))
        .collect();
    let i = (0..batch as u64)
        .map(|b| b * 3 % 11 + (b << 33) % 5)
        .collect();
    (s, i)
}

#[test]
fn device_permutations_are_the_hosts_per_seed_and_index() {
    let Some(l) = gpu() else { return };
    for n in [0usize, 1, 2, 3, 17, 255, 1000, 4097] {
        let batch = 70;
        let (seeds, idx) = chains(batch);
        let out = buf(4 * batch * n);
        perm(&l, up(&l, &seeds), up(&l, &idx), out, n, batch).unwrap();
        let got: Vec<u32> = l.read(out, batch * n).unwrap();
        for b in 0..batch {
            let mut want = vec![0u64; n];
            Stream::from_owner_seed(seeds[b])
                .permutation_into(idx[b], &mut want)
                .unwrap();
            let want: Vec<u32> = want.iter().map(|&v| v as u32).collect();
            assert_eq!(got[b * n..(b + 1) * n], want[..], "n {n} chain {b}");
        }
    }
}

#[test]
fn device_weighted_keys_are_the_hosts_bitwise() {
    let Some(l) = gpu() else { return };
    let n = 5000;
    let w: Vec<f64> = (0..n)
        .map(|m| match m % 7 {
            0 => 0.0,
            1 => 1e-300,
            2 => 1e12,
            3 => 1.0,
            _ => 0.001 + (m as f64 * 0.37).sin().abs() * 3.0,
        })
        .collect();
    let wd = up(&l, &w);
    let out = buf(8 * n);
    for (seed, index) in [(0, 0), (1, 5), (SEEDS[2], 3), (u64::MAX, 1 << 35), (42, 9)] {
        keys(&l, seed, index, wd, out, n).unwrap();
        let got: Vec<f64> = l.read(out, n).unwrap();
        let mut want = vec![0.0; n];
        Stream::from_owner_seed(seed)
            .weighted_keys_into(index, &w, &mut want)
            .unwrap();
        for m in 0..n {
            assert_eq!(
                got[m].to_bits(),
                want[m].to_bits(),
                "seed {seed} index {index} item {m}"
            );
        }
    }
}

#[test]
fn device_select_is_the_hosts_on_64_bits() {
    let Some(l) = gpu() else { return };
    let batch = 3000;
    let seeds: Vec<u64> = (0..batch).map(|b| SEEDS[b % SEEDS.len()]).collect();
    let idx: Vec<u64> = (0..batch as u64).map(|b| b / 6).collect();
    let (sd, id, out) = (up(&l, &seeds), up(&l, &idx), buf(8 * batch));
    // 2^63 + 5 and 3 * 2^62 reject often: the loop must consume the same words as the host.
    for n in [
        1u64,
        2,
        3,
        7,
        1000,
        (1 << 32) + 1,
        (1 << 63) + 5,
        3 << 62,
        u64::MAX,
    ] {
        below(&l, sd, id, n, out, batch).unwrap();
        let got: Vec<u64> = l.read(out, batch).unwrap();
        for b in 0..batch {
            let mut want = [0u64];
            Stream::from_owner_seed(seeds[b])
                .fill_below(n, idx[b], &mut want)
                .unwrap();
            assert_eq!(got[b], want[0], "n {n} seed {} index {}", seeds[b], idx[b]);
        }
    }
}
