"""ESPIRiT's calibration eigensolve on cuSOLVER against the current device path (the
``ec-cusolver`` wheel; lanes/l9e/cusolver.md).

Per C and fixture, every path runs the device stage on the same input: the current inverse
iteration (bitwise the host) and cuSOLVER heevd/heevj in complex128 and complex64. Reported per
path: the median device time (CUDA events, warm-up discarded), the kept count, the eigenvalue
deviation from the current path (over the common kept set, of the top eigenvalue), the map
deviation (max |d| / peak, maps as published: phase referenced to coil 0) and the SENSE-combine
deviation of the same coil images through each path's maps (``sense_combine_into``). The host
stage at ``RAYON_NUM_THREADS=8`` is timed cold (``cache_max_mb=0``).
"""

import argparse
import os
import tempfile
import time

import numpy as np
import torch

PATHS = ["inverse", "syevd64", "syevj64", "syevd32", "syevj32"]


def _cfft(x, inverse):
    f = np.fft.ifft2 if inverse else np.fft.fft2
    x = np.fft.ifftshift(x, axes=(-2, -1))
    return np.fft.fftshift(f(x, norm="ortho"), axes=(-2, -1))


def fixture(kind, c, n, seed):
    g = np.random.default_rng(seed)
    noise = g.standard_normal((c, n, n)) + 1j * g.standard_normal((c, n, n))
    if kind == "random":
        return noise.astype(np.complex64)
    yy, xx = (np.mgrid[:n, :n] - n / 2) / n
    img = ((xx**2 + (yy / 1.3) ** 2) < 0.12) * (1.0 + 0.3 * np.cos(9 * xx)) + 0j
    ang = 2 * np.pi * np.arange(c) / c
    cy, cx = 0.45 * np.sin(ang), 0.45 * np.cos(ang)
    s = np.exp(-((yy[None] - cy[:, None, None]) ** 2 + (xx[None] - cx[:, None, None]) ** 2) / 0.18)
    s = s * np.exp(1j * (ang[:, None, None] + 3 * (xx[None] * cx[:, None, None])))
    k = _cfft(s * img[None], False)
    k = k + 1e-3 * np.abs(k).max() / n * noise
    return k.astype(np.complex64)


def run_device(gpu_stage, st, batch, path, reps, dump=None):
    os.environ["SPECTRAMR_EC_CUSOLVER"] = "" if path == "inverse" else path
    if dump:
        os.environ["SPECTRAMR_EC_EIG_DUMP"] = dump
    opts = st._plane_options()
    out = gpu_stage.stage("ESPIRiTSensitivityTransform", batch, opts).check()
    os.environ.pop("SPECTRAMR_EC_EIG_DUMP", None)
    times = []
    for i in range(reps + 1):
        if i == reps and path != "inverse":
            os.environ["SPECTRAMR_EC_CS_HOSTTIME"] = "1"

        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        gpu_stage.stage("ESPIRiTSensitivityTransform", batch, opts).check()
        b.record()
        torch.cuda.synchronize()
        if i:
            times.append(a.elapsed_time(b))
    os.environ.pop("SPECTRAMR_EC_CUSOLVER", None)
    os.environ.pop("SPECTRAMR_EC_CS_HOSTTIME", None)
    m = out["sensitivity_complex"]
    m = (m["data"] if isinstance(m, dict) else m).cpu().numpy()
    return float(np.median(times)), m


def eigs(path):
    rows = {}
    with open(path) as f:
        for line in f:
            tag, _, mat, keep, *v = line.split()
            rows[(tag, int(mat))] = (int(keep), np.array(v, float))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--coils", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--fixtures", nargs="+", default=["phantom", "random"])
    p.add_argument("--paths", nargs="+", default=PATHS)
    p.add_argument("--host", type=int, default=1)
    p.add_argument("--batch", type=int, default=1)
    a = p.parse_args()
    import spectramr.data.plane as T
    import spectramr_io as nat
    from spectramr.data.plane.project.espirit_sensitivity import ESPIRiTSensitivityTransform
    from spectramr_io import gpu, gpu_stage

    gpu.init()
    ver = nat.gpu_init_cusolver(gpu._torch_library("nvidia.cusolver", "libcusolver"))
    print(f"gpu {torch.cuda.get_device_name(0)} cusolver {ver}", flush=True)
    tmp = tempfile.mkdtemp()
    for fx in a.fixtures:
        for c in a.coils:
            acs = 24 if c <= 16 else 34
            st = ESPIRiTSensitivityTransform(acs_size=acs, kernel_size=5, keys=("input",),
                                             cache_max_mb=0)  # fmt: skip
            k = fixture(fx, c, a.size, seed=c)
            x = torch.from_numpy(k[None, ..., None].copy())
            batch = {"input": x.expand(a.batch, *x.shape[1:]).contiguous().cuda()}
            img = _cfft(k, True).astype(np.complex64)
            res = {}
            for path in a.paths:
                dump = os.path.join(tmp, f"{fx}_{c}_{path}.txt")
                t, m = run_device(gpu_stage, st, batch, path, a.reps, dump)
                maps = np.ascontiguousarray(m[0, ..., 0])
                comb = np.empty(img.shape[1:], np.complex64)
                nat.sense_combine_into(img, maps, comb)
                ev = eigs(dump)
                res[path] = (t, maps, comb, ev)
            t0, m0, s0, e0 = res["inverse"]
            keep0, lam0 = next(iter(e0.values()))
            print(f"{fx} B={a.batch} C={c} n={25 * c} inverse: {t0:.1f} ms keep {keep0} top {lam0[0]:.6e}",
                  flush=True)  # fmt: skip
            for path in a.paths[1:]:
                t, m, s, e = res[path]
                keep, lam = next(iter(e.values()))
                j = min(keep, keep0)
                dl = np.abs(lam[:j] - lam0[:j]).max() / lam0[0]
                dm = np.abs(m.astype(np.complex128) - m0).max() / np.abs(m0).max()
                ds = np.abs(s.astype(np.complex128) - s0).max() / np.abs(s0).max()
                print(f"{fx} C={c} {path}: {t:.1f} ms keep {keep} eig {dl:.2e} map {dm:.2e} "
                      f"sense {ds:.2e}", flush=True)  # fmt: skip
            if a.host:
                os.environ["RAYON_NUM_THREADS"] = "8"
                ht = []
                for _ in range(2):
                    with T.draw_scope("p0", pass_index=0, seed=13):
                        t1 = time.perf_counter()
                        h = st(T.Subject(input=T.ScalarImage(tensor=x[0].clone()), file_id="p0"))
                        ht.append(1e3 * (time.perf_counter() - t1))
                os.environ["RAYON_NUM_THREADS"] = "1"
                hm = h["sensitivity_complex"].data.numpy()[..., 0]
                same = np.array_equal(hm.view(np.uint32), m0.view(np.uint32))
                print(f"{fx} C={c} host t=8 cold: {min(ht):.1f} ms (bitwise inverse: {same})",
                      flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
