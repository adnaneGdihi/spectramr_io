"""Print the test files of one CI shard: `python ci/shard.py K N < files`.

The slowest file goes to the shard with the least work so far. `ci/test_seconds.txt` holds the files that take longer than
`USUAL` seconds on a runner; a file it does not name counts as `USUAL`. Every file is in exactly one shard.
"""

import sys
from pathlib import Path

USUAL = 3.0


def seconds(path: Path) -> dict[str, float]:
    """`{test file: seconds}` of the lines `seconds file`."""
    rows = (
        line.split()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line[:1] not in ("", "#")
    )
    return {name: float(cost) for cost, name in rows}


def shards(files: list[str], n: int, cost: dict[str, float]) -> list[list[str]]:
    """`files` over `n` shards of about equal cost; the same for any order of `files`."""
    out: list[list[str]] = [[] for _ in range(n)]
    load = [0.0] * n
    for name in sorted(set(files), key=lambda f: (-cost.get(f, USUAL), f)):
        k = load.index(min(load))
        out[k].append(name)
        load[k] += cost.get(name, USUAL)
    return out


if __name__ == "__main__":
    k, n = int(sys.argv[1]), int(sys.argv[2])
    if not 0 <= k < n:
        sys.exit(f"shard {k} of {n} does not exist")
    known = seconds(Path(__file__).with_name("test_seconds.txt"))
    print(*sorted(shards(sys.stdin.read().split(), n, known)[k]), sep="\n")
