"""The synthetic mixed ISMRMRD file, shared by the native reader tests."""

import pytest
from ismrmrd_helpers import mixed_file


@pytest.fixture
def mixed(tmp_path):
    return mixed_file(tmp_path)
