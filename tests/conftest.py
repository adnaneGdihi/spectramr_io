"""The synthetic mixed ISMRMRD file, shared by the native reader tests; the quantile rank rule."""

import pytest
from ismrmrd_helpers import mixed_file


def pytest_configure(config):
    # Pins the extension's quantile rank rule to the installed torch's; no spectramr import needed.
    import spectramr_io
    from spectramr_io.gpu import _torch_ranks_in_input_dtype

    native = spectramr_io._native
    # `quantile_rank_rule` is parity-only; the production wheel has just the setter.
    if getattr(native, "quantile_rank_rule", lambda: None)() is None:
        native.set_quantile_rank_rule(_torch_ranks_in_input_dtype())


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
