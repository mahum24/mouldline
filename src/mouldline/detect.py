"""Deciding whether a part goes on down the line, and saying where it is wrong.

A patch classifier is fitted on the training folder, and a part's score is its
worst patch. That choice matters: averaging over patches hides a small defect
on a large part, and a line rejects a part for one bad place and not for its
average condition.

Two thresholds are then chosen on the validation images, never on the test
folder. Above the upper one the part is rejected, below the lower one it is
passed, and between them it is sent to a person. A line that stops for every
uncertain part is not automated; a line that guesses on them ships defects.
The point of reporting both numbers together is that the trade is visible.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from . import features
from .data import Item

#: Clean patches kept per clean image while fitting. Every patch of every
#: clean image would be nine tenths of a million rows of mostly identical
#: background, and the classifier learns nothing from the ninth repeat.
CLEAN_PATCHES_PER_IMAGE = 6

#: Patches from a defective image that do not touch the defect are kept too,
#: because they are the hardest negatives there are: same part, same lighting.
NEAR_PATCHES_PER_IMAGE = 8

SETTINGS = {"max_iter": 300, "learning_rate": 0.08, "max_depth": 6}


@dataclass
class Decision:
    name: str
    score: float
    defective: bool
    call: str
    located: bool | None = None

    def as_dict(self) -> dict:
        return {
            "part": self.name,
            "score": round(self.score, 4),
            "defective": self.defective,
            "call": self.call,
            "located": self.located,
        }


@dataclass
class Detector:
    model: HistGradientBoostingClassifier | None = None
    pass_below: float = 0.0
    reject_above: float = 1.0
    rows_fitted: int = 0
    importance: dict[str, float] = field(default_factory=dict)

    def fit(self, items: list[Item], seed: int = 0) -> "Detector":
        rng = np.random.default_rng(seed)
        blocks: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        for item in items:
            matrix, corners = features.describe(item.image())
            marked = features.patch_labels(item.mask(), corners)
            if item.defective:
                keep = list(np.flatnonzero(marked))
                negatives = np.flatnonzero(~marked)
                if negatives.size:
                    keep += list(
                        rng.choice(
                            negatives,
                            size=min(NEAR_PATCHES_PER_IMAGE, negatives.size),
                            replace=False,
                        )
                    )
            else:
                keep = list(
                    rng.choice(
                        matrix.shape[0],
                        size=min(CLEAN_PATCHES_PER_IMAGE, matrix.shape[0]),
                        replace=False,
                    )
                )
            if not keep:
                continue
            blocks.append(matrix[keep])
            labels.append(marked[keep])
        matrix = np.vstack(blocks)
        target = np.concatenate(labels)
        self.model = HistGradientBoostingClassifier(random_state=seed, **SETTINGS)
        self.model.fit(matrix, target)
        self.rows_fitted = int(matrix.shape[0])
        self.importance = self._importance(matrix, target)
        return self

    def _importance(self, matrix: np.ndarray, target: np.ndarray) -> dict[str, float]:
        """How much each feature moves the patch score, by replacing it with its median."""
        sample = matrix[:: max(matrix.shape[0] // 2000, 1)]
        baseline = self.model.predict_proba(sample)[:, 1]
        medians = np.median(matrix, axis=0)
        scores: dict[str, float] = {}
        for index, name in enumerate(features.FEATURE_NAMES):
            altered = sample.copy()
            altered[:, index] = medians[index]
            moved = self.model.predict_proba(altered)[:, 1]
            scores[name] = float(np.mean(np.abs(moved - baseline)))
        total = sum(scores.values())
        if total:
            scores = {k: v / total for k, v in scores.items()}
        return dict(sorted(scores.items(), key=lambda kv: -kv[1]))

    def patch_scores(self, image: np.ndarray):
        matrix, corners = features.describe(image)
        return self.model.predict_proba(matrix)[:, 1], corners

    def score(self, item: Item) -> tuple[float, tuple[int, int]]:
        """The part's score and the patch that produced it."""
        scores, corners = self.patch_scores(item.image())
        best = int(np.argmax(scores))
        return float(scores[best]), corners[best]

    def choose_thresholds(
        self, items: list[Item], target_recall: float = 0.95, automation_floor: float = 0.0
    ) -> "Detector":
        """Set the pass and reject bands on validation images only.

        The reject threshold is the lowest score that still calls every
        defective part it needs to; the pass threshold is set so that the
        parts passed automatically carry almost no defects. What is left in
        between goes to a person.
        """
        scored = [(self.score(item)[0], item.defective) for item in items]
        defect_scores = sorted(s for s, d in scored if d)
        clean_scores = sorted(s for s, d in scored if not d)
        if defect_scores:
            index = int((1 - target_recall) * len(defect_scores))
            self.pass_below = defect_scores[min(index, len(defect_scores) - 1)]
        if clean_scores:
            self.reject_above = float(np.percentile(clean_scores, 99))
        if self.reject_above < self.pass_below:
            self.reject_above = self.pass_below
        return self

    def decide(self, item: Item) -> Decision:
        score, corner = self.score(item)
        if score >= self.reject_above:
            call = "reject"
        elif score < self.pass_below:
            call = "pass"
        else:
            call = "hand off"
        located = None
        if item.defective:
            row, col = corner
            patch = features.PATCH
            window = item.mask()[row : row + patch, col : col + patch]
            located = bool(np.asarray(window).any())
        return Decision(item.name, score, item.defective, call, located)


def summarise(decisions: list[Decision]) -> dict:
    """What the line gets: how much is automatic, and what it costs."""
    total = len(decisions)
    automatic = [d for d in decisions if d.call in ("pass", "reject")]
    passed = [d for d in decisions if d.call == "pass"]
    rejected = [d for d in decisions if d.call == "reject"]
    handed = [d for d in decisions if d.call == "hand off"]
    escaped = [d for d in passed if d.defective]
    wasted = [d for d in rejected if not d.defective]
    defective = [d for d in decisions if d.defective]
    located = [d for d in defective if d.located]
    return {
        "parts": total,
        "defective": len(defective),
        "automatic": len(automatic),
        "automation_rate": round(len(automatic) / total, 4) if total else None,
        "passed": len(passed),
        "rejected": len(rejected),
        "handed_off": len(handed),
        "defects_passed": len(escaped),
        "escape_rate_of_passed": round(len(escaped) / len(passed), 5) if passed else None,
        "clean_parts_rejected": len(wasted),
        "false_reject_rate": round(len(wasted) / len(rejected), 4) if rejected else None,
        "recall_of_defects": round(
            sum(1 for d in defective if d.call != "pass") / len(defective), 4
        )
        if defective
        else None,
        "located_share_of_defects": round(len(located) / len(defective), 4)
        if defective
        else None,
    }
