"""Read-only census of the loader knobs the experiment corpus sets (nothing is edited).

    python native/profile/_arm_census.py [experiments/]

Walks every YAML, flattens it to leaf names, and tallies per ``dataset_type`` which arms use
patch sampling and the queue/worker knobs. This is the size of the surface the new data layer
must honour without touching a YAML (plan owner decision 4).
"""

import collections
import json
import sys
from pathlib import Path

import yaml

KNOBS = (
    "patch_size",
    "queue_length",
    "samples_per_volume",
    "num_workers",
    "persistent_workers",
    "prefetch_factor",
    "pin_memory",
    "reserved_cores",
    "multiprocessing_context",
    "worker_timeout_s",
    "shuffle_subjects",
    "shuffle_patches",
    "max_length",
    "digital_twin",
)


def leaves(node, out):
    if isinstance(node, dict):
        for k, v in node.items():
            out.setdefault(str(k), v)
            leaves(v, out)
    elif isinstance(node, list):
        for v in node:
            leaves(v, out)


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments")
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    per_type = collections.defaultdict(collections.Counter)
    knob_values = collections.defaultdict(collections.Counter)
    unreadable = 0
    for path in sorted(root.rglob("*.yaml")):
        try:
            doc = yaml.load(path.read_text(), Loader=loader)
        except Exception:
            unreadable += 1
            continue
        flat: dict = {}
        leaves(doc, flat)
        dtype = str(flat.get("dataset_type", "<unset>"))
        per_type[dtype]["arms"] += 1
        for k in KNOBS:
            if k in flat and flat[k] not in (None, False):
                per_type[dtype][k] += 1
                if k in (
                    "num_workers",
                    "prefetch_factor",
                    "persistent_workers",
                    "samples_per_volume",
                ):
                    knob_values[k][str(flat[k])] += 1
    cols = ["arms", *KNOBS]
    print(f"{'dataset_type':<16}" + "".join(f"{c[:11]:>12}" for c in cols))
    for dtype, c in sorted(per_type.items(), key=lambda kv: -kv[1]["arms"]):
        print(f"{dtype:<16}" + "".join(f"{c[k]:>12}" for k in cols))
    print(f"unreadable YAML: {unreadable}")
    for k, vals in knob_values.items():
        print(f"{k}: {dict(vals.most_common(6))}")
    out = Path(__file__).resolve().parent / "results" / "arm_census.json"
    out.write_text(
        json.dumps(
            {
                "per_type": {k: dict(v) for k, v in per_type.items()},
                "values": {k: dict(v) for k, v in knob_values.items()},
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
