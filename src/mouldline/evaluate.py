"""Running the comparisons and writing the reports the README is built from."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import data, detect, line

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


def _write(name: str, payload: dict) -> Path:
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / name
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def _decide_all(detector: detect.Detector, items: list[data.Item], label: str) -> list[detect.Decision]:
    started = time.time()
    out: list[detect.Decision] = []
    for number, item in enumerate(items, start=1):
        out.append(detector.decide(item))
        if number % 200 == 0 or number == len(items):
            print(
                f"  {label} {number}/{len(items)} ({time.time() - started:.0f}s)",
                flush=True,
            )
    return out


def run(limit: int | None = None, target_recall: float = 0.95) -> dict:
    """Fit on the training folder, set the bands on validation, report on test."""
    fit, check = data.ksdd2_fit_and_check()
    test = data.ksdd2("test")
    if limit:
        fit, check, test = fit[:limit], check[: limit // 2 or 1], test[: limit // 2 or 1]

    started = time.time()
    detector = detect.Detector().fit(fit)
    print(f"  fitted on {detector.rows_fitted:,} patches ({time.time() - started:.0f}s)", flush=True)
    detector.choose_thresholds(check, target_recall=target_recall)
    print(
        f"  bands: pass below {detector.pass_below:.4f}, reject above {detector.reject_above:.4f}",
        flush=True,
    )

    on_check = _decide_all(detector, check, "validation")
    on_test = _decide_all(detector, test, "test")
    magnetic = data.magnetic()
    on_magnetic = _decide_all(detector, magnetic, "second surface")

    report = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "patch": {"side": detect.features.PATCH, "stride": detect.features.STRIDE},
        "settings": detect.SETTINGS,
        "target_recall": target_recall,
        "patches_fitted": detector.rows_fitted,
        "bands": {
            "pass_below": round(detector.pass_below, 4),
            "reject_above": round(detector.reject_above, 4),
        },
        "counts": {
            "fit": data.counts(fit),
            "validation": data.counts(check),
            "test": data.counts(test),
            "second_surface": data.counts(magnetic),
        },
        "validation": detect.summarise(on_check),
        "test": detect.summarise(on_test),
        "second_surface": detect.summarise(on_magnetic),
        "importance": {k: round(v, 4) for k, v in detector.importance.items()},
        "score_separation": _separation(on_test),
        "worst_passed": [d.as_dict() for d in sorted(
            (d for d in on_test if d.call == "pass" and d.defective),
            key=lambda d: -d.score,
        )[:5]],
    }
    _write("detection.json", report)

    rates = line.rates_from(report["test"], report["counts"]["test"]["defect_rate"])
    _write("line.json", line_report(rates))
    return report


def _separation(decisions: list[detect.Decision]) -> dict:
    defective = np.array([d.score for d in decisions if d.defective])
    clean = np.array([d.score for d in decisions if not d.defective])
    if not defective.size or not clean.size:
        return {}
    return {
        "median_score_defective": round(float(np.median(defective)), 4),
        "median_score_clean": round(float(np.median(clean)), 4),
        "p95_score_clean": round(float(np.percentile(clean, 95)), 4),
        "p05_score_defective": round(float(np.percentile(defective, 5)), 4),
        "overlap": round(
            float(np.mean(defective[:, None] < clean[None, :])), 4
        ),
    }


def line_report(rates: dict) -> dict:
    """The three arrangements, and what they do as the line speeds up."""
    arrangements = ("manual", "automatic", "triage")
    headline = {
        name: line.simulate(name, rates).as_dict() for name in arrangements
    }
    by_cycle = {}
    for cycle in (6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 30.0):
        by_cycle[f"{cycle:g}"] = {
            name: line.simulate(name, rates, cycle_seconds=cycle).as_dict()
            for name in arrangements
        }
    by_inspectors = {}
    for people in (1, 2, 3):
        by_inspectors[str(people)] = {
            name: line.simulate(name, rates, cycle_seconds=8.0, inspectors=people).as_dict()
            for name in arrangements
        }
    by_person_skill = {}
    for recall in (0.80, 0.90, 0.95, 0.99):
        by_person_skill[f"{recall:g}"] = {
            name: line.simulate(name, rates, person_recall=recall).as_dict()
            for name in arrangements
        }
    return {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "measured_rates": {k: round(v, 5) for k, v in rates.items()},
        "declared": {
            "cycle_seconds": line.CYCLE_SECONDS,
            "inspection_seconds": line.INSPECTION_SECONDS,
            "shift_hours": line.SHIFT_HOURS,
            "person_recall": line.PERSON_RECALL,
            "person_false_reject": line.PERSON_FALSE_REJECT,
        },
        "at_declared_settings": headline,
        "by_cycle_seconds": by_cycle,
        "by_inspectors_at_8s_cycle": by_inspectors,
        "by_person_recall": by_person_skill,
    }
