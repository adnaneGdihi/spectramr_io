"""The synthetic mixed ISMRMRD file, shared by the native reader tests; the quantile rank rule."""

import pytest
from _parity_skip import pytest_collection_modifyitems  # noqa: F401
from ismrmrd_helpers import mixed_file


def pytest_configure(config):
    # Pins the extension's quantile rank rule to the installed torch's; no spectramr import needed.
    from spectramr_io.gpu import ensure_quantile_rank_rule

    ensure_quantile_rank_rule()


@pytest.fixture
def mixed(tmp_path):
    return mixed_file(tmp_path)


@pytest.fixture
def torch213_rank_rule():
    """The rank rule the quantile-dependent goldens were recorded under (torch <= 2.13)."""
    native = pytest.importorskip("spectramr_io")
    before = native.quantile_rank_rule()
    native.set_quantile_rank_rule(True)
    yield
    native.set_quantile_rank_rule(before)
