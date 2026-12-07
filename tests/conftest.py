"""The synthetic mixed ISMRMRD file, shared by the native reader tests; the quantile rank rule."""

import pytest
from ismrmrd_helpers import mixed_file


def pytest_configure(config):
    # Sets the extension's quantile rank rule to the installed torch's, as every spectramr import does.
    import spectramr.core.native_extension  # noqa: F401


@pytest.fixture
def mixed(tmp_path):
    return mixed_file(tmp_path)


@pytest.fixture
def torch213_rank_rule():
    """The rank rule the quantile-dependent goldens were recorded under (torch <= 2.13)."""
    native = pytest.importorskip("spectramr_native")
    before = native.quantile_rank_rule()
    native.set_quantile_rank_rule(True)
    yield
    native.set_quantile_rank_rule(before)
