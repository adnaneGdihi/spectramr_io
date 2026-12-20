"""The old source names the `volume` and `m4raw_group` kinds absorbed: each raises through
`DatasetIndex` and `DatasetIndex.refuse`, naming the kind and the option value that replace it,
and the generated option table lists the kinds only. A spelling in another case is unknown."""

from __future__ import annotations

import pytest

native = pytest.importorskip("spectramr_io")

RETIRED = {
    "universal_nifti": ("volume", "layout", "universal"),
    "bids_paired": ("volume", "layout", "images"),
    "field_ref": ("volume", "layout", "images"),
    "oracle_bssfp": ("volume", "layout", "bssfp"),
    "contrast_aware_paired": ("volume", "layout", "contrast"),
    "fmri_bold_series": ("volume", "layout", "series"),
    "quantitative": ("volume", "layout", "maps"),
    "cine": ("volume", "layout", "frames"),
    "fmri_volume": ("volume", "layout", "fmri"),
    "unpaired_domain": ("volume", "layout", "unpaired"),
    "m4raw_repetition": ("m4raw_group", "group", "repetitions"),
    "m4raw_triplet": ("m4raw_group", "group", "contrasts"),
    "m4raw_repetition_triplet": ("m4raw_group", "group", "repetitions_x_contrasts"),
    "kspace_volume": ("m4raw_group", "group", "merged"),
}
PC = [("precision", "single"), ("compute", None)]


def _text(old: str) -> str:
    kind, option, value = RETIRED[old]
    return f'dataset family "{old}" was retired; use kind "{kind}" with {option}="{value}"'


@pytest.mark.parametrize("old", sorted(RETIRED))
def test_an_old_name_raises_naming_its_kind_and_option(old):
    _kind, option, value = RETIRED[old]
    for options in (PC, [*PC, (option, value)]):
        with pytest.raises(ValueError) as e:
            native.DatasetIndex(old, [], options)
        assert str(e.value) == _text(old)
    with pytest.raises(ValueError) as e:
        native.DatasetIndex.refuse(old, [])
    assert str(e.value) == _text(old)


@pytest.mark.parametrize("name", ["M4RAW_TRIPLET", "Bids_Paired", "kspace-volume"])
def test_another_spelling_is_unknown_not_folded(name):
    with pytest.raises(ValueError, match=f'unknown dataset family "{name}"'):
        native.DatasetIndex(name, [], PC)


def test_the_option_table_lists_kinds_and_no_old_name():
    table = pytest.importorskip("spectramr_io.dataset_option_table")
    assert not hasattr(table, "DATASET_ALIASES")
    assert not set(RETIRED) & set(table.DATASET_OPTIONS)
    assert {"volume", "m4raw_group"} <= set(table.DATASET_OPTIONS)


def test_a_member_plan_is_refused_under_the_kind():
    with pytest.raises(NotImplementedError, match="file_format|.mha"):
        native.DatasetIndex.refuse("volume", [("layout", "images"), ("file_format", ".mha")])
    with pytest.raises(ValueError, match="give layout as one of"):
        native.DatasetIndex.refuse("volume", [("file_format", ".mha")])
