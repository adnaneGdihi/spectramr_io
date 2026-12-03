# native/ — Rust data-plane kernels (`spectramr_native`)

Torch stays the numeric core. This project is for the **host side**: loader manipulations that
yield batches, and the artifact/snapshot/log writers. Nothing here sits inside the autograd graph.

```bash
mise install rust@stable      # toolchain (once)
make -C native setup          # maturin into the active venv
make -C native develop        # build + install (portable x86-64-v2, AVX2/AVX-512 chosen at run time)
make -C native test lint
make -C native profile        # every scenario in profile/   (DEVICE=cpu to opt out of the GPU)
make -C native scalene-loader_m4raw   # Scalene on one scenario (REPS=40 DEVICE=cpu): ranked Python/native/system split
```

Scenarios on the project's own classes: `loader_m4raw` (dataset, collate, loader on the M4Raw
phantom), `normalization_ops`, `writers_real` (checkpoint, `OutputWriter`, snapshot PNG). Scalene
starts only around the timed repetitions (`SPECTRAMR_SCALENE=1`), and `_scalene_top.py` drops the
constant `threading.py` row (~75%, idle threads) before ranking.

Layout: `crates/spectramr_native/` (PyO3 + rust-numpy, abi3-py312) · `profile/` (scenarios +
`_harness.py`, results in gitignored `profile/results/`) · `tests/` · `Makefile`.

## Rules the code follows

- **Vectorisation:** hot loops are `multiversion` functions (AVX-512 / AVX2 / baseline picked at run
  time). Verify in the binary with `make -C native check-simd`; never ship `develop-native`.
- **Cache:** parallel work is split in 192 KiB chunks (in+out). That assumes a >=256 KiB L2 on the
  cluster CPUs, which has not been checked there; confirm with `lscpu` and resize `CHUNK` if not.
- **Zero copy:** torch allocates (pinned) memory; Rust fills it through `*_into` functions.
- **Threads:** `set_num_threads` sizes rayon to share cores with torch/MKL; resizing raises.
- **FFT, coil maps, losses:** stay in torch (cuFFT/cuBLAS/MKL, autograd). `fft2c` remains the one
  owner of the centering/normalisation semantics (non-negotiable 2).

## Poisson-disc rep masks (UNWIRED)

`poisson_masks[_into]` ports the per-item draw `_draw_poisson` (`data/transforms/rep_mask_patterns.py`),
and `poisson_disc[_into]` ports its core, `variable_density_poisson_disc`. Each call draws one batch,
runs rayon across the samples and writes one `(B, H, W)` bool buffer. Sample `b` uses Philox4x32-10
keyed by `(seed, first_index + b)`, so the output does not depend on the thread count. The contract
and the points where this port differs from Python are listed in `src/poisson.rs`.

The masks match Python **in distribution only**, because the generator is Philox and not torch.
`tests/test_poisson.py` compares the count, density profile and achieved R over many seeds. The
q-map is the only output that is bitwise identical. **Nothing in `src/` calls this kernel yet.**
Wiring it into `_draw_poisson` is a later phase, and it would change every Poisson rep mask that is
already drawn. `profile/poisson_mask.py` has not been run yet.

The loop stamps discs one at a time in a random order, and its memory access is scattered. It has no
`multiversion` SIMD variant. Measured on a shared laptop (256x256, R=4): the Python draw takes about 34 ms per mask; Rust takes 1.65 ms called once per mask, 0.44 ms per mask batched by 8, 0.27 ms batched by 64. The masks agree in distribution with Python's, not bit for bit.

## GPU (not built yet)

The `cuda` cargo feature is off. When a profile shows a host-side step that belongs on the device,
compile for `sm_60` (P100), `sm_70` (V100), `sm_75` (local T500), `sm_89` (Ada) plus PTX, and share
torch's stream and allocator; otherwise prefer `torch.compile`/Triton. Nothing needs `nvcc` today.

Numbers from a laptop are relative (AVX-512 + a T500 here). `scripts/profiling/submit_profile_array.sh`
is a different tool: it runs `spectramr profile` (Scalene, end to end, one arm per array task), so it
does not run these scenarios. The two are complementary -- Scalene finds *which* host code is hot in a
real run, these scenarios compare *back ends* for one operation. Running `make -C native profile` on a
cluster node would need a Rust toolchain there (not tried) and `sbatch --wrap --gpus 1`.
