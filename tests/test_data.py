"""The splits have to be reproducible and must not overlap."""
from __future__ import annotations

import numpy as np
import pytest

from mouldline import data


def test_the_validation_split_is_stable_and_disjoint():
    fit, check = data.ksdd2_fit_and_check()
    assert fit and check
    assert not {i.name for i in fit} & {i.name for i in check}
    again_fit, again_check = data.ksdd2_fit_and_check()
    assert [i.name for i in check] == [i.name for i in again_check]


def test_the_validation_share_is_about_what_it_says():
    fit, check = data.ksdd2_fit_and_check()
    share = len(check) / (len(fit) + len(check))
    assert abs(share - data.VALIDATION_SHARE) < 0.05


def test_the_test_folder_is_not_in_the_training_folders():
    fit, check = data.ksdd2_fit_and_check()
    test = {i.name for i in data.ksdd2("test")}
    assert not test & {i.name for i in fit}
    assert not test & {i.name for i in check}


def test_a_part_is_defective_when_its_annotation_is_marked():
    items = data.ksdd2("test")
    defective = next(i for i in items if i.defective)
    clean = next(i for i in items if not i.defective)
    assert np.asarray(defective.mask()).any()
    assert not np.asarray(clean.mask()).any()


def test_the_second_surface_is_labelled_by_its_folder():
    items = data.magnetic(limit=200)
    assert items
    assert any(i.defective for i in items)
    assert any(not i.defective for i in items)
    assert all(i.source == "magnetic" for i in items)


def test_counts_do_not_divide_by_zero():
    assert data.counts([])["defect_rate"] is None


def test_a_missing_source_says_how_to_get_it(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "RAW", tmp_path)
    with pytest.raises(FileNotFoundError, match="fetch.py"):
        data.ksdd2("train")
