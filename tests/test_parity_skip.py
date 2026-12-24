"""The collection hook skips what needs an absent parity binding, and nothing that needs a shipped one."""

import subprocess
import sys
import textwrap
from types import SimpleNamespace

import _parity_skip as hook
import pytest

GONE = "zz_parity_" + "only_fn"  # spelled in pieces: this file must not match itself


@pytest.fixture
def helpers(tmp_path, monkeypatch):
    (tmp_path / "zz_helper.py").write_text(
        textwrap.dedent(
            """
            import native

            def direct():
                return native.GONE()

            TABLE = {"k": lambda: native.GONE()}
            CODE = "import spectramr_io as s; s.GONE()"

            def via_table():
                return TABLE["k"]()

            def via_string():
                return CODE

            def via_getattr():
                return getattr(native, "GONE")

            def production():
                return native.split_records()
            """.replace("GONE", GONE)
        )
    )
    monkeypatch.setattr(hook, "HERE", tmp_path)
    hook._module.cache_clear()
    yield
    hook._module.cache_clear()


@pytest.mark.parametrize("func", ["direct", "via_table", "via_string", "via_getattr"])
def test_a_missing_parity_name_is_found_however_the_test_reaches_it(helpers, func):
    assert GONE in hook.refs("zz_helper", func)


def test_a_production_name_is_not_a_parity_name(helpers):
    assert hook.refs("zz_helper", "production") & {GONE} == set()


def _item(tmp_path, func):
    marks = []
    it = SimpleNamespace(
        fspath=tmp_path / "zz_helper.py", name=func, originalname=func, add_marker=marks.append
    )
    return it, marks


@pytest.mark.parametrize(("func", "skipped"), [("via_table", True), ("production", False)])
def test_the_hook_marks_only_what_needs_an_absent_name(
    helpers, monkeypatch, tmp_path, func, skipped
):
    monkeypatch.setattr(hook, "_absent", lambda: {GONE})
    it, marks = _item(tmp_path, func)
    hook.pytest_collection_modifyitems(None, [it])
    assert bool(marks) is skipped
    if skipped:
        assert GONE in marks[0].kwargs["reason"]


def test_a_module_that_touches_an_absent_name_at_import_is_skipped_with_its_reason(tmp_path):
    name = "degrade_" + "table"
    (tmp_path / "spectramr_io").mkdir()
    (tmp_path / "spectramr_io" / "__init__.py").write_text(
        "import types\n_native = types.ModuleType('_native')\n"
    )
    (tmp_path / "test_at_import.py").write_text(
        f"import spectramr_io\nspectramr_io.{name}()\ndef test_x():\n    pass\n"
    )
    (tmp_path / "test_ok.py").write_text("def test_y():\n    pass\n")
    env = {"PYTHONPATH": f"{tmp_path}{':'}{':'.join(sys.path)}", "PATH": ""}
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "_parity_skip", "--noconftest", "-p", "no:cacheprovider", "-rs", str(tmp_path)],
        capture_output=True, text=True, env=env, cwd=tmp_path,
    ).stdout  # fmt: skip
    assert "1 passed, 1 skipped" in out and name in out and "error" not in out.lower()
