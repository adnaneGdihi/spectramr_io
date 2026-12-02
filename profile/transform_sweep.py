"""Time every public transform in spectramr.data.transforms on a synthetic sample.

P0(b) of the native data-layer plan: one ranked table of per-transform cost, so the Rust
candidates are chosen from measurements. Nothing is guessed silently: a transform that cannot
be built without arguments, or that fails on the synthetic sample, is listed with the reason,
and coverage (timed / total) is printed. Host-only; the device flag is for a uniform CLI.
"""

import importlib
import inspect
import pkgutil
import signal

import torch
import torchio as tio
from _harness import Recorder, bench, parse_args, resolve_device
from spectramr.data import transforms as pkg

SIZE, KEYS_MAX, LIMIT_S = 128, 8, 30


def discover() -> dict[str, type]:
    found = {}
    for info in pkgutil.iter_modules(pkg.__path__):
        mod = importlib.import_module(f"spectramr.data.transforms.{info.name}")
        for name, obj in vars(mod).items():
            if (
                inspect.isclass(obj)
                and obj.__module__ == mod.__name__
                and issubclass(obj, (tio.Transform, torch.nn.Module))
                and not name.startswith("_")
            ):
                found[f"{info.name}.{name}"] = obj
    return found


def provision(key: str):
    """A plausible value for a missing subject key, chosen by its name."""
    g = torch.Generator().manual_seed(0)
    if "kspace" in key or "k_space" in key:
        return torch.randn(8, SIZE, SIZE, dtype=torch.complex64, generator=g)
    return tio.ScalarImage(tensor=torch.rand(1, SIZE, SIZE, 1, generator=g))


class SweepTimeoutError(Exception):
    pass


def _alarm(*_):
    raise SweepTimeoutError


def prepare(cls):
    """Return (callable, note) or raise; fills missing subject keys named in KeyError."""
    obj = cls()
    if isinstance(obj, torch.nn.Module):
        x = torch.randn(2, 8, SIZE, SIZE, dtype=torch.complex64)
        try:
            obj(x)
            return (lambda: obj(x)), "nn.Module, complex (2,8,128,128)"
        except ValueError:  # volume modules unpack (B, C, D, H, W)
            x = torch.rand(1, 1, 32, 64, 64)
            obj(x)
            return (lambda: obj(x)), "nn.Module, real (1,1,32,64,64)"
    subject = tio.Subject(
        image=provision("image"),
        target=provision("target"),
        kspace=provision("kspace"),  # ESPIRiT looks for kspace_raw / kspace / input
        file_id="sweep_000",  # mask transforms seed from file_id
    )
    for _ in range(KEYS_MAX):
        try:
            obj(subject)
            return (lambda: obj(subject)), f"subject keys {sorted(subject.keys())}"
        except KeyError as exc:
            key = str(exc.args[0]).strip("'\"")
            if key in subject:
                raise
            value = provision(key)
            if isinstance(value, tio.Image):
                subject.add_image(value, key)
            else:
                subject[key] = value
    raise RuntimeError("more missing keys than KEYS_MAX")


def main() -> None:
    args = parse_args(__doc__)
    device = resolve_device(args.device)
    rec = Recorder("transform_sweep", device)
    signal.signal(signal.SIGALRM, _alarm)
    classes = discover()
    timed, skipped = [], []
    for key, cls in sorted(classes.items()):
        signal.alarm(LIMIT_S)
        try:
            fn, note = prepare(cls)
            stats = bench(fn, on_cuda=False, warmup=1, reps=max(3, args.reps // 4))
            timed.append((stats["median_ms"], key, note, stats))
        except SweepTimeoutError:
            skipped.append((key, f"timeout > {LIMIT_S}s"))
        except TypeError as exc:
            skipped.append((key, f"needs constructor args: {str(exc)[:70]}"))
        except Exception as exc:
            skipped.append((key, f"{type(exc).__name__}: {str(exc)[:70]}"))
        finally:
            signal.alarm(0)
    for _, key, note, stats in sorted(timed, reverse=True):
        rec.add(key, note[:22], stats)
    print(f"\ncoverage: {len(timed)} timed / {len(classes)} transforms ({len(skipped)} skipped)")
    for key, why in skipped:
        print(f"  SKIP {key}: {why}")


if __name__ == "__main__":
    main()
