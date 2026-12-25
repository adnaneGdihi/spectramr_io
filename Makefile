# spectramr-io: Rust data-plane kernels + profiling harness.
# Run from the repo root: `make help`.

SHELL := /bin/bash
export PATH := $(or $(CARGO_HOME),$(HOME)/.cargo)/bin:$(PATH)

# The virtualenv to build into: the active one, else .venv in this repo.
VENV   ?= $(if $(VIRTUAL_ENV),$(VIRTUAL_ENV),$(abspath .venv))
# A spectraMR checkout. The test conftest and the profile scenarios import `spectramr` from it;
# targets that need it say so, and fail on the import rather than skip when it is unset.
SPECTRAMR_ROOT ?=
SPECTRAMR_SRC  := $(if $(SPECTRAMR_ROOT),$(SPECTRAMR_ROOT)/src)
# Extra `maturin build` flags, e.g. COMPAT="--compatibility manylinux_2_28 --zig" for a manylinux tag.
COMPAT ?=
PY     := $(VENV)/bin/python
MATURIN := VIRTUAL_ENV=$(VENV) $(VENV)/bin/maturin
SO     = $(shell $(PY) -c "import spectramr_io as m,glob,os;print(glob.glob(os.path.dirname(m.__file__)+'/*.so')[0])" 2>/dev/null)
# Profiling is one light process by default (see profile/README in this file's help).
NICE   ?= nice -n 10
DEVICE ?= auto
# Scalene refuses to profile < 1 s of runtime, so it needs more repetitions than `profile`.
REPS   ?= 150
SCEN   := $(basename $(notdir $(filter-out profile/_%.py,$(wildcard profile/*.py))))
# The bindings only the tests call. Dev and test builds carry them; `make build` (the shipped
# wheel) does not. NATIVE_PARITY= builds the production export list.
NATIVE_PARITY ?= --features parity

.PHONY: help coverage doctor env setup develop develop-native build test lint fmt check-simd vendor-bench profile profile-% scalene-% clean

help:
	@echo "make doctor         - what this machine can build/run: toolchain, nvcc, MKL in torch, CPU/GPU (exit 1 if a required tool is missing)"
	@echo "make env            - toolchain, CPU vector width, cache sizes, GPU, MKL (what we build/measure on)"
	@echo "make setup          - install maturin into the venv with uv (rust comes from: mise install rust@stable)"
	@echo "make develop        - build the extension (release, portable x86-64-v2 + run-time AVX2/AVX-512, parity bindings) into the venv"
	@echo "make develop-native - same with -C target-cpu=native; LOCAL ONLY, never ship this wheel"
	@echo "make build          - wheel into target/wheels/ (production: no parity bindings; COMPAT=... for a manylinux tag)"
	@echo "make test           - cargo test + pytest tests (SPECTRAMR_ROOT=<spectraMR checkout> adds the tests that import spectramr)"
	@echo "make lint           - clippy -D warnings, rustfmt --check, ruff on this repo"
	@echo "make check-simd     - count zmm/ymm instructions in the built .so (proves vectorization)"
	@echo "make vendor-bench   - Rust vs MKL vs an AOCL library (ARGS=...), to decide a vendor backend on AMD"
	@echo "make coverage       - static matrix: which data-layer feature runs on torchio / python / Rust, and what is unwired"
	@echo "make profile        - every scenario in profile/ (DEVICE=auto|cuda|cpu, one process, niced)"
	@echo "make profile-<name> - one scenario, e.g. make profile-kspace_magnitude"
	@echo "make scalene-<name> - Scalene (CPU, Python/native/system split) on one scenario -> profile/results/scalene/"
	@echo "scenarios: $(SCEN)"

doctor:
	$(PY) doctor.py

env:
	@rustc --version; cargo --version; $(MATURIN) --version
	@lscpu | grep -E "Model name|L1d|L2|L3"
	@grep -m1 -oE "avx512f|avx2" /proc/cpuinfo | sort -u | tr '\n' ' '; echo
	@nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
	@$(PY) -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'mkl',torch.backends.mkl.is_available(),'threads',torch.get_num_threads())"

setup:
	uv pip install --python $(PY) "maturin>=1.9.4,<2"

develop:
	$(MATURIN) develop --release $(NATIVE_PARITY)

develop-native:
	RUSTFLAGS="-C target-cpu=native" $(MATURIN) develop --release $(NATIVE_PARITY)

build:
	$(MATURIN) build --release --out target/wheels $(COMPAT)

test:
	cargo test --release $(NATIVE_PARITY)
	PYTHONPATH=$(SPECTRAMR_SRC) $(PY) -m pytest tests -q

lint:
	cargo clippy --all-targets --release -- -D warnings
	cargo clippy --all-targets --release --features parity -- -D warnings
	cargo fmt --check
	$(VENV)/bin/ruff check .

fmt:
	cargo fmt

check-simd:
	@test -n "$(SO)" || { echo "build first: make develop"; exit 1; }
	@echo "$(SO)"; for r in zmm ymm xmm; do printf "%s: " $$r; objdump -d --no-show-raw-insn "$(SO)" | grep -c $$r; done

vendor-bench:
	$(NICE) $(PY) profile/_vendor_libs.py $(ARGS)

coverage:
	@$(PY) profile/coverage_matrix.py

profile:
	@for s in $(SCEN); do $(MAKE) --no-print-directory profile-$$s || exit $$?; done

profile-%:
	PYTHONPATH=$(SPECTRAMR_SRC) $(NICE) $(PY) profile/$*.py --device $(DEVICE)

# --cpu-only: Scalene's GPU/memory modes were measured at 12-25x overhead (scripts/profiling/).
# hotspots.json comes from spectraMR's own parser (SPECTRAMR_ROOT), not a second one.
scalene-%:
	mkdir -p profile/results/scalene
	SPECTRAMR_SCALENE=1 PYTHONPATH=$(SPECTRAMR_SRC) $(NICE) $(PY) -m scalene run --off --cpu-only --profile-all \
	  -o profile/results/scalene/$*.json profile/$*.py --- --device $(DEVICE) --reps $(REPS) --inprocess
	PYTHONPATH=$(SPECTRAMR_SRC) $(PY) $(SPECTRAMR_ROOT)/scripts/profiling/scalene_hotspots.py profile/results/scalene/$*.json -o profile/results/scalene/$*.hotspots.json
	$(PY) profile/_scalene_top.py profile/results/scalene/$*.json

clean:
	cargo clean
	rm -f profile/results/*.jsonl
