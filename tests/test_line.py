"""The line simulation has to be arithmetic, not optimism."""
from __future__ import annotations

import pytest

from mouldline import line

RATES = {
    "defect_rate": 0.10,
    "hand_off_share": 0.25,
    "recall_of_defects": 0.95,
    "clean_reject_share": 0.02,
}


def test_every_part_ends_up_somewhere():
    out = line.simulate("automatic", RATES, seed=1)
    accounted = out.good_shipped + out.defects_shipped + out.clean_scrapped
    caught = out.parts - accounted
    assert 0 <= caught <= out.parts
    assert accounted <= out.parts


def test_a_perfect_detector_ships_no_defects():
    perfect = dict(RATES, recall_of_defects=1.0, clean_reject_share=0.0, hand_off_share=0.0)
    out = line.simulate("automatic", perfect, seed=2)
    assert out.defects_shipped == 0
    assert out.clean_scrapped == 0


def test_manual_sends_every_part_to_a_person():
    out = line.simulate("manual", RATES, seed=3)
    assert out.inspected_by_person == out.parts


def test_automatic_sends_nobody_to_a_person():
    out = line.simulate("automatic", RATES, seed=3)
    assert out.inspected_by_person == 0
    assert out.inspector_busy_share == 0.0


def test_a_faster_line_than_a_person_builds_a_queue():
    slow = line.simulate("manual", RATES, cycle_seconds=20.0, seed=4)
    fast = line.simulate("manual", RATES, cycle_seconds=6.0, seed=4)
    assert slow.mean_wait_seconds < 1.0
    assert fast.mean_wait_seconds > 60.0
    assert fast.longest_queue > slow.longest_queue


def test_more_inspectors_shorten_the_wait():
    one = line.simulate("manual", RATES, cycle_seconds=6.0, inspectors=1, seed=5)
    three = line.simulate("manual", RATES, cycle_seconds=6.0, inspectors=3, seed=5)
    assert three.mean_wait_seconds < one.mean_wait_seconds


def test_a_worse_inspector_ships_more_defects():
    good = line.simulate("manual", RATES, person_recall=0.99, seed=6)
    poor = line.simulate("manual", RATES, person_recall=0.80, seed=6)
    assert poor.defects_shipped > good.defects_shipped


def test_rates_come_out_of_the_measured_summary():
    summary = {
        "parts": 1000,
        "defective": 100,
        "rejected": 120,
        "handed_off": 250,
        "clean_parts_rejected": 30,
        "recall_of_defects": 0.9,
    }
    rates = line.rates_from(summary, defect_rate=0.1)
    assert rates["hand_off_share"] == pytest.approx(0.25)
    assert rates["clean_reject_share"] == pytest.approx(30 / 900)
    assert rates["recall_of_defects"] == 0.9


def test_an_empty_queue_waits_for_nothing():
    assert line._queue([], 10.0, 1) == (0.0, 0, 0.0)
