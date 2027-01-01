"""Time L9g's CUDA simulation stages against the host stage through the plane.

Per stage and batch size: the device call (``gpu_stage.stage``; CUDA events, warm, median, the
output allocation included), its host-side enqueue time alone (no sync inside the window: when it
reaches the device time the call is launch-bound), and the host stage per item at each
``--threads`` for B = 1, in interleaved rounds. ``--check`` prints max |diff| / peak against the
host for item 0.
"""

import argparse
import statistics
import time

import torch
from _harness import Recorder, bench, load_native, resolve_device

ROOT = 13


def _twin(chain, size):
    import spectramr.data.plane.project as P
    from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
    from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
    from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

    def make(sz):
        flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
        flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
        return DigitalTwinSimulator(im_size=sz, marker_type="none", mask_axis="phase",
                                    phase_encode_axis=-2, **flags)  # fmt: skip

    return P.DigitalTwinDegradation(TwinProvider(make, size=size), pe_axis="W")


def cases(c, nx, ny):
    import spectramr.data.plane.project as P

    s2r = lambda axis: P.Sim2RankDegradationTransform(  # noqa: E731
        axis=axis, theta=(0.2, 0.9), phase_encode_axis=-1)
    full = ("b0", "b0_distortion", "b1", "chemical_shift", "eddy_current", "gradient_nonlinearity",
            "magic_angle", "motion", "gibbs", "rf_crosstalk", "rf_zipper", "spike_noise")
    return {
        "Sim2Rank/gibbs": ("Sim2RankDegradationTransform", s2r("gibbs"), "input", (c, nx, ny, 1), "c"),
        "Sim2Rank/rigid_motion": ("Sim2RankDegradationTransform", s2r("rigid_motion"), "input",
                                  (c, nx, ny, 1), "c"),
        "Sim2Rank/b0": ("Sim2RankDegradationTransform", s2r("b0"), "input", (c, nx, ny, 1), "c"),
        "Twin/b0+eddy+cs": ("DigitalTwinDegradation", _twin(("b0", "eddy_current", "chemical_shift"),
                                                            (nx, ny)), "kspace", (2 * c, nx, ny, 1), "f"),
        "Twin/full": ("DigitalTwinDegradation", _twin(full, (nx, ny)), "kspace", (2 * c, nx, ny, 1), "f"),
        "NonCartesian/radial": ("NonCartesianSimulationTransform",
                                P.NonCartesianSimulationTransform(pattern="radial"), "input",
                                (c, nx, ny, 1), "f"),
        "MRFSpiral": ("MRFSpiralTrajectorySimulation",
                      P.MRFSpiralTrajectorySimulation(schedule="golden_angle", n_timepoints=20,
                                                      seed=3, frames_per_input=6),
                      "input", (c, nx, ny, 1), "f"),
        "SliceProfile": ("SliceProfileTransform",
                         P.SliceProfileTransform(slice_thickness_mm=4.0, keys=("input",)),
                         "input", (c, nx, ny, 32), "f"),
        "Resolution": ("ResolutionDegradation",
                       P.ResolutionDegradation(fractions=[0.5], slice_thickness_mm_choices=[2.0]),
                       "input", (c, nx, ny, 8), "f"),
        "B0": ("RandomB0Distortion", P.RandomB0Distortion(max_displacement=2.0, p=1.0), "input",
               (c, nx, ny, 8), "f"),
        "HardwareUnwarp": ("HardwareUnwarp", P.HardwareUnwarp(_unwarp_artifact()), "input",
                           (c, nx, ny, 8), "f"),
        "ULF": ("SimulateULFFromQMaps", P.SimulateULFFromQMaps(3.0, run_seed=7), ULF, (c, nx, ny, 1), "f"),
        "NufftRecon/iterative": ("NufftAdjointRecon", _nufft(nx, ny), "kspace",
                                 (2 * c, nx // 2, 2 * ny, 1), "f"),
    }  # fmt: skip


# SimulateULFFromQMaps' maps from one uniform draw: PD, T1 in ms, T2 in ms.
ULF = {"pd": lambda v: v, "t1": lambda v: 300.0 + 1000.0 * v, "t2": lambda v: 40.0 + 80.0 * v}


def _nufft(nx, ny):
    from spectramr_io.subjects.transform import NativeStage, Transform

    opts = {"kspace_key": "kspace", "keys": ["input"], "density_compensation": "iterative",
            "dcf_iterations": 3, "grid_factor": 2, "kernel_width": 6, "kbwidth": 2.34,
            "precision_mode": "single", "im_size": [nx, ny], "trajectory": "golden_angle",
            "trajectory_scale": 1.0}  # fmt: skip

    class Shell(NativeStage, Transform):
        _plane_stage = "NufftAdjointRecon"

    class Recon:  # a built row reads its options as the call's overrides
        def _plane_options(self):
            return dict(opts)

        def __call__(self, subject):
            import spectramr_io as nat

            return nat.plane_stage_apply(Shell(), subject, overrides=dict(opts))

    return Recon()


def _unwarp_artifact():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
    from _stage_cuda_sim_cases import _unwarp_artifact as make

    return make()


def _enqueue(fn, reps):
    torch.cuda.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
        torch.cuda.synchronize()
    return statistics.median(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batches", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--shape", type=int, nargs=3, default=[4, 256, 256])
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--host-reps", type=int, default=3)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--ops", nargs="*", default=None)
    args = p.parse_args()
    if load_native() is None:
        raise SystemExit(1)
    import spectramr.data.plane as T
    import spectramr_io as nat
    from spectramr_io import gpu, gpu_stage

    device = resolve_device(args.device)
    gpu.init()
    rec = Recorder("stage_cuda_sim", device)
    print(f"host threads {nat.num_threads()}")
    print(f"gpu {torch.cuda.get_device_name(device)}")
    table = cases(*args.shape)
    for rnd in range(args.rounds):
        for b in args.batches:
            g = torch.Generator().manual_seed(b)
            for name in args.ops or list(table):
                stage_name, st, key, shape, kind = table[name]
                v = torch.rand((b, *shape), generator=g)
                if kind == "c":
                    v = torch.complex(v, torch.rand((b, *shape), generator=g))
                maps = key if isinstance(key, dict) else {key: lambda v: v}
                ids = [f"p{k}" for k in range(b)]
                o, params = st._plane_options(), f"B={b} {shape} {v.dtype}"

                eye = torch.eye(4, dtype=torch.float64).expand(b, 4, 4).clone()
                imgs = {k: {"data": f(v).to(device), "affine": eye} for k, f in maps.items()}

                seeds = [nat.plane_draw_seed(ROOT, 0, f, stage_name, "0") for f in ids]

                def fn(imgs=imgs, o=o, ids=ids, stage_name=stage_name, seeds=seeds):
                    return gpu_stage.stage(stage_name, imgs | {"file_id": ids}, o, seeds=seeds)

                rec.add(f"{name}/cuda r{rnd}", params,
                        bench(fn, on_cuda=True, warmup=3, reps=args.reps, items=b))
                print(f"  {name} B={b} enqueue {1e3 * _enqueue(fn, args.reps):.3f} ms")
                if b != 1:
                    continue
                # One thread count per process (RAYON_NUM_THREADS, scripts/bench_body.sh).
                for t in [nat.num_threads()]:

                    def hf(st=st, v=v, maps=maps):
                        e = {k: T.ScalarImage(tensor=f(v)[0].clone()) for k, f in maps.items()}
                        s = T.Subject(**e, file_id="p0")
                        with T.draw_scope("p0", pass_index=0, seed=ROOT):
                            return st(s)

                    rec.add(f"{name}/host t={t} r{rnd}", params,
                            bench(hf, on_cuda=False, warmup=1, reps=args.host_reps, items=1))
                if rnd == 0:
                    want = hf()["input"].data
                    got = fn()["input"]
                    got = (got["data"] if isinstance(got, dict) else got)[0].cpu()
                    gr = torch.view_as_real(got) if got.is_complex() else got
                    wr = torch.view_as_real(want) if want.is_complex() else want
                    err = float((gr - wr).abs().max() / wr.abs().max())
                    print(f"  parity {name}: max|diff|/peak {err:.3g} bitwise {torch.equal(gr, wr)}")


if __name__ == "__main__":
    main()
