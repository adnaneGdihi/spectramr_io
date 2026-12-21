#!/usr/bin/env bash
# A shipped wheel carries the `cuda` feature, links no CUDA library at build time, and imports and runs
# its CPU path on a host with no GPU; a CUDA request that cannot be met raises instead of degrading.
set -euo pipefail
wheel=$(readlink -f "$1")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
python3 -m venv "$work/venv"
"$work/venv/bin/pip" install -q numpy "$wheel"
unzip -q "$wheel" '*.so' -d "$work/so"
for so in $(find "$work/so" -name '*.so'); do
  if readelf -d "$so" | grep -E 'NEEDED.*(libcuda|libcudart|libcufft|libnvrtc|libcublas)'; then
    echo "::error::$so links a CUDA library at build time; the driver must be opened at run time"; exit 1
  fi
done
cd "$work"  # off the source tree, so the installed wheel is what imports
"$work/venv/bin/python" - <<'PY'
import numpy as np
import spectramr_io as m
from spectramr_io import _native, gpu

features = m.compiled_features()
assert "cuda" in features, f"wheel built without cuda: {features}"
assert gpu.available() and "cuda" in m.reorient_backends()
assert m.cpu_features()[-1] == "baseline"
try:
    _native.gpu_init("/nonexistent/libcufft.so", "/nonexistent/libnvrtc.so")
except Exception as e:  # a missing library must raise, not fall back to the host
    print("CUDA request without a driver raised:", type(e).__name__)
else:
    raise SystemExit("gpu_init succeeded with no CUDA library")
print(m.__file__, features)
PY
