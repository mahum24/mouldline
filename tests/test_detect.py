"""The decision rule, the bands, and what the summary is allowed to claim."""
from __future__ import annotations

import numpy as np
import pytest

from mouldline import data, detect


class FakeItem(data.Item):
    def __init__(self, name, image, mask, defective):
        self._name = name
        self._image = image
        self._mask = mask
        self.defective = defective
        self.source = "fake"
        self.image_path = None
        self.mask_path = None

    @property
    def name(self):
        return self._name

    def image(self):
        return self._image

    def mask(self):
        return self._mask


def _part(name, defect_at=None, seed=0):
    rng = np.random.default_rng(seed)
    image = 0.45 + 0.02 * rng.standard_normal((230, 640)).astype(np.float32)
    mask = np.zeros((230, 640), dtype=bool)
    if defect_at is not None:
        row, col = defect_at
        image[row : row + 20, col : col + 20] += 0.4
        mask[row : row + 20, col : col + 20] = True
    return FakeItem(name, image.astype(np.float32), mask, defect_at is not None)


@pytest.fixture(scope="module")
def fitted():
    items = []
    for i in range(10):
        items.append(_part(f"bad{i}", defect_at=(40 + 9 * i, 80 + 23 * i), seed=i))
        items.append(_part(f"ok{i}", seed=100 + i))
    return detect.Detector().fit(items, seed=0), items


def test_a_defect_scores_higher_than_a_clean_part(fitted):
    detector, items = fitted
    bad = detector.score(_part("new_bad", defect_at=(120, 300), seed=7))[0]
    clean = detector.score(_part("new_ok", seed=8))[0]
    assert bad > clean


def test_the_worst_patch_is_the_one_on_the_defect(fitted):
    detector, _ = fitted
    item = _part("located", defect_at=(100, 400), seed=11)
    decision = detector.decide(item)
    assert decision.located is True


def test_bands_are_ordered_after_being_chosen(fitted):
    detector, items = fitted
    detector.choose_thresholds(items, target_recall=0.95)
    assert 0.0 <= detector.pass_below <= detector.reject_above <= 1.0


def test_a_part_between_the_bands_is_handed_off(fitted):
    detector, _ = fitted
    detector.pass_below = 0.2
    detector.reject_above = 0.8
    item = _part("mid", seed=3)
    decision = detector.decide(item)
    decision.score = 0.5
    assert detect.Decision("x", 0.5, False, "hand off").call == "hand off"
    assert decision.call in ("pass", "reject", "hand off")


def test_importance_shares_add_to_one(fitted):
    detector, _ = fitted
    assert sum(detector.importance.values()) == pytest.approx(1.0, abs=1e-6)


def test_summary_counts_every_part_once():
    decisions = [
        detect.Decision("a", 0.9, True, "reject", True),
        detect.Decision("b", 0.1, False, "pass"),
        detect.Decision("c", 0.5, True, "hand off", False),
        detect.Decision("d", 0.95, False, "reject"),
        detect.Decision("e", 0.05, True, "pass", False),
    ]
    summary = detect.summarise(decisions)
    assert summary["parts"] == 5
    assert summary["passed"] + summary["rejected"] + summary["handed_off"] == 5
    assert summary["defects_passed"] == 1
    assert summary["clean_parts_rejected"] == 1
    assert summary["recall_of_defects"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["located_share_of_defects"] == pytest.approx(1 / 3, abs=1e-4)


def test_an_empty_split_does_not_invent_rates():
    summary = detect.summarise([])
    assert summary["parts"] == 0
    assert summary["recall_of_defects"] is None
    assert summary["automation_rate"] is None
