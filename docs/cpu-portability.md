# CPU portability

How to target an OS or architecture other than Linux x86-64. Only Linux x86-64 is supported: it is
the only target whose tests pass and whose wheel has been released. OS-specific calls live in
`crates/spectramr_io/src/core/os/`.

## Cross type-check (any target)

`ci/cross_check.sh <rust target> <zig target>` is what CI runs. It builds the C dependencies with
zig and runs `cargo check` with and without the bindings.

```bash
rustup target add aarch64-unknown-linux-gnu aarch64-apple-darwin x86_64-pc-windows-gnu
pip install ziglang==0.17.1          # into the python3 the script finds
ci/cross_check.sh aarch64-unknown-linux-gnu aarch64-linux-gnu
ci/cross_check.sh aarch64-apple-darwin aarch64-macos
ci/cross_check.sh x86_64-pc-windows-gnu x86_64-windows-gnu
```

The script writes its `cc` and `ar` wrappers to a temporary directory. `cc` is `zig cc -target
<zig target>` with cc-rs's `--target=<rust triple>` argument dropped, which zig cannot parse; `ar`
is `zig ar`.

## ARM Linux wheel and tests under qemu

Real ARM hardware is the better route: `cargo test` and `ci/check_wheel.sh` run there unchanged, and
the `rust-arm` CI job and the `aarch64` wheel legs use GitHub's ARM runners. Without it, emulation
works as follows. Keep every directory outside `$HOME` if it is small.

1. **Linker.** Copy the two wrappers from `ci/cross_check.sh` to files, with
   `-target aarch64-linux-gnu.2.28` (the manylinux floor; without `.2.28` the test binaries ask for
   a newer glibc than the sysroot below has).
2. **qemu, Python and sysroot**, all without root:

   ```bash
   conda create -p $D/qemu -c conda-forge qemu-execve-aarch64
   conda create -p $D/armpy --platform linux-aarch64 -c conda-forge \
       python=3.12 numpy pytest scipy h5py nibabel pydicom pillow scikit-image
   CONDA_SUBDIR=linux-aarch64 conda install -p $D/armpy -c conda-forge sysroot_linux-aarch64=2.28
   uv pip install --python-platform aarch64-manylinux_2_28 --python-version 3.12 --target $D/armsite \
       --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
       --index-strategy unsafe-best-match "torch==2.14.*"
   S=$D/armpy/aarch64-conda-linux-gnu/sysroot
   ```

3. **Environment** for the cross build:

   ```bash
   export CC_aarch64_unknown_linux_gnu=$D/cc AR_aarch64_unknown_linux_gnu=$D/ar
   export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=$D/cc PYO3_CROSS_PYTHON_VERSION=3.12
   export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="$D/qemu/bin/qemu-aarch64 -L $S"
   ```

4. **Rust core tests:**
   `cargo test --profile gate --target aarch64-unknown-linux-gnu --no-default-features`
5. **Wheel:** `maturin build --release --target aarch64-unknown-linux-gnu --compatibility
   manylinux_2_28 -i python3.12`. `--features` replaces the list in `pyproject.toml`, so a test
   build needs `--features parity,cuda`.
6. **Python tests.** Unzip the wheel to `$D/unz`. Use `qemu-execve-run-aarch64`, not
   `qemu-aarch64`, so that tests which start a subprocess work.

   ```bash
   export QEMU_LD_PREFIX=$S QEMU_SET_ENV=LD_LIBRARY_PATH=$D/armpy/lib
   ignore=$(python3 ci/spectramr_dependents.py tests | sed 's/^/--ignore=/')
   PYTHONPATH=$D/unz:$D/armsite $D/qemu/bin/qemu-execve-run-aarch64 $D/armpy/bin/python3.12 \
       -m pytest tests -q -rf $ignore
   ```

**Cost.** Each LTO wheel build took about 13 minutes on 3 cores. The Rust core tests took 8 minutes
to build and 8 to run. The Python suite runs on one emulated core and did not finish in 3 hours: the
numpy and pure-Python reference solutions in the solver tests exceed 10 minutes each.

## What each target still needs

**ARM Linux.** Results of the emulated run (December 2026):

- Rust core: 2,030 passed, 2 failed. One was an x87 test, now limited to x86-64. The other,
  `a_child_forked_while_the_hint_lock_is_held_can_submit`, aborts inside qemu
  (`qemu_plugin_vcpu_init__async`). The suite was not rerun afterwards.
- Python: about 88% of the tests ran before the time limit, 7,670 passing and 16 failing; the rest
  are untested.

| Failures | What is known |
|---|---|
| 7 `test_degrade_catalogue{2,3}` pinned digests | digests were recorded on x86; size of the difference not measured |
| 4 `test_norm_dtypes` percentile, `negzero` | signed zeros differ from torch's |
| `test_csm_calibrated` rounding (1), `test_csm_power_iter` start draw (1) | a tolerance is exceeded |
| 2 `test_nufft_cuda` init | one reports no `nvidia` module in the emulated Python; the other not examined |
| 1 `test_parity_skip` | the inner pytest printed nothing; cause unconfirmed |

To do: run on ARM hardware, decide per-architecture reference digests, settle the failures, record
benchmarks, and write NEON kernels only where a benchmark shows a gap. The CUDA paths have not run.

**macOS (Apple silicon).** Type-checks only. Needs a native build and test run, a release leg, and
benchmarks. `cpus=` raises (no thread affinity), the memory guard counts only the swap already
allocated, and nothing has been tried against case-insensitive file systems.

**Windows x86-64.** Type-checks with the GNU toolchain only; MSVC is unchecked. Needs a native build
and test run. Behaviour that differs by construction: positional reads move the file cursor, file
identity uses the volume serial, file index and `ChangeTime`, read-ahead hints do nothing
(`advise_*` returns 0), lock files take the directory's ACL, and `cpus=` raises.

**AMD x86-64.** The Rust paths are chosen by CPU feature, not vendor. The `mkl` feature's `auto`
backend runs Rust off Intel. `make vendor-bench` decides whether a vendor library is worth a
backend; no AMD machine has run it.
