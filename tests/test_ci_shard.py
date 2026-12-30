"""The split of the test files over the shards of CI."""

import subprocess
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ci"))

shard = import_module("shard")


def test_every_file_is_in_one_shard_and_the_work_is_even():
    cost = {"slow": 60.0, "b": 30.0, "c": 30.0}
    files = ["slow", "b", "c", *(f"f{i}" for i in range(40))]
    parts = shard.shards(files, 3, cost)
    assert sorted(f for part in parts for f in part) == sorted(files)
    work = [sum(cost.get(f, shard.USUAL) for f in part) for part in parts]
    assert max(work) - min(work) <= shard.USUAL
    assert parts == shard.shards(files[::-1], 3, cost)


def test_the_table_names_files_that_exist():
    known = shard.seconds(ROOT / "ci" / "test_seconds.txt")
    assert known and all((ROOT / name).is_file() for name in known)


def test_the_command_prints_the_files_of_a_shard():
    def run(*args):
        return subprocess.run(
            [sys.executable, str(ROOT / "ci" / "shard.py"), *args],
            input="a b c d",
            capture_output=True,
            text=True,
        )

    assert sorted((run("0", "2").stdout + run("1", "2").stdout).split()) == ["a", "b", "c", "d"]
    assert run("2", "2").returncode != 0
