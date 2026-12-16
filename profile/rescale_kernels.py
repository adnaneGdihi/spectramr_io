"""Per-kernel CUDA time of device RescaleIntensity(0, 100) and of torch's equivalent, then the
intensity bench rows for the percentile stages (where the time of the order-statistic path goes).
"""

import subprocess
import sys

import torch
from _harness import load_native
from torch.profiler import ProfilerActivity, profile


def main() -> None:
    nat = load_native()
    if nat is None:
        raise SystemExit(1)
    from spectramr_io import gpu
    from transform_cuda_intensity import options

    gpu.init()
    print(f"gpu {torch.cuda.get_device_name(0)}")
    for b in (1, 8):
        x = torch.rand((b, 1, 256, 256, 96), generator=torch.Generator().manual_seed(b)).cuda()
        o, _ = options("RescaleIntensity(0,100)")
        out = torch.empty_like(x)
        for _ in range(5):
            gpu.transform("RescaleIntensity", x, o, out=out)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(10):
                gpu.transform("RescaleIntensity", x, o, out=out)
            torch.cuda.synchronize()
        print(f"--- device RescaleIntensity(0,100) B={b}, 10 calls")
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
    subprocess.run([sys.executable, "transform_cuda_intensity.py", "--ops", "RescaleIntensity",
                    "RescaleIntensity(0,100)", "Gamma", "ZNormalization", "--threads", "1", "8"], check=False)


if __name__ == "__main__":
    main()
