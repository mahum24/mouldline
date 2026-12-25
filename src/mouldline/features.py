"""Features a camera above a conveyor can afford.

The constraint comes first. A part passes the camera once, the decision has to
be made before the next one arrives, and the computer doing it sits in a
cabinet on the factory floor with no graphics card in it. So every feature
here is a few passes over the pixels: local contrast at three scales, the
residual left after a morphological opening, gradient statistics, and local
entropy. None of them needs a trained network and all of them run on a CPU.

The unit is a patch, not an image. A defect on a moulded part is small and
local, and a whole-image average hides it. Each patch is classified on its own
and the part's decision is made from its worst patch.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

#: Patch side in pixels. Large enough to hold a defect and its surroundings,
#: small enough that a defect fills a usable share of it.
PATCH = 64

#: Patch stride. Half a patch, so every pixel sits inside two patches in each
#: direction and a defect on a boundary is still seen whole somewhere.
STRIDE = 32

#: Scales, in pixels, at which local contrast is measured.
SCALES = (3, 9, 27)

FEATURE_NAMES = (
    "mean",
    "std",
    "p05",
    "p95",
    "range",
    "contrast_3",
    "contrast_9",
    "contrast_27",
    "tophat_max",
    "tophat_mean",
    "blackhat_max",
    "grad_mean",
    "grad_max",
    "grad_p99",
    "entropy",
    "laplace_abs_mean",
    "laplace_abs_max",
    "row_position",
    "col_position",
)


def to_grey(image: np.ndarray) -> np.ndarray:
    """A single channel in [0, 1], whatever came in."""
    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., :3].mean(axis=2)
    if array.max() > 1.5:
        array = array / 255.0
    return array


def _entropy(patch: np.ndarray, bins: int = 16) -> float:
    counts, _ = np.histogram(patch, bins=bins, range=(0.0, 1.0))
    total = counts.sum()
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0] / total
    return float(-(probabilities * np.log2(probabilities)).sum())


def planes(grey: np.ndarray) -> dict[str, np.ndarray]:
    """The per-pixel maps every patch feature is read out of.

    Computed once for the whole image because a sliding patch would otherwise
    recompute the same filter hundreds of times.
    """
    out: dict[str, np.ndarray] = {"grey": grey}
    for scale in SCALES:
        smooth = ndimage.uniform_filter(grey, size=scale * 2 + 1)
        out[f"contrast_{scale}"] = grey - smooth
    out["tophat"] = grey - ndimage.grey_opening(grey, size=(9, 9))
    out["blackhat"] = ndimage.grey_closing(grey, size=(9, 9)) - grey
    gy, gx = np.gradient(grey)
    out["grad"] = np.hypot(gx, gy)
    out["laplace"] = np.abs(ndimage.laplace(grey))
    return out


def patch_grid(shape: tuple[int, int], patch: int = PATCH, stride: int = STRIDE):
    """Top-left corners of every patch, clipped to stay inside the image."""
    rows, cols = shape
    row_starts = list(range(0, max(rows - patch, 0) + 1, stride)) or [0]
    col_starts = list(range(0, max(cols - patch, 0) + 1, stride)) or [0]
    if row_starts[-1] + patch < rows:
        row_starts.append(rows - patch)
    if col_starts[-1] + patch < cols:
        col_starts.append(cols - patch)
    for row in row_starts:
        for col in col_starts:
            yield row, col


def describe(image: np.ndarray, patch: int = PATCH, stride: int = STRIDE):
    """Every patch of one image as a feature row, with where it came from.

    Returns the feature matrix and the list of (row, col) corners, in the same
    order, so a patch's prediction can be put back where it belongs.
    """
    grey = to_grey(image)
    maps = planes(grey)
    rows, cols = grey.shape
    features: list[list[float]] = []
    corners: list[tuple[int, int]] = []
    for row, col in patch_grid(grey.shape, patch, stride):
        window = slice(row, row + patch), slice(col, col + patch)
        block = maps["grey"][window]
        gradient = maps["grad"][window]
        laplace = maps["laplace"][window]
        tophat = maps["tophat"][window]
        blackhat = maps["blackhat"][window]
        features.append(
            [
                float(block.mean()),
                float(block.std()),
                float(np.percentile(block, 5)),
                float(np.percentile(block, 95)),
                float(block.max() - block.min()),
                *[float(np.abs(maps[f"contrast_{s}"][window]).max()) for s in SCALES],
                float(tophat.max()),
                float(tophat.mean()),
                float(blackhat.max()),
                float(gradient.mean()),
                float(gradient.max()),
                float(np.percentile(gradient, 99)),
                _entropy(block),
                float(laplace.mean()),
                float(laplace.max()),
                row / max(rows - patch, 1),
                col / max(cols - patch, 1),
            ]
        )
        corners.append((row, col))
    return np.asarray(features, dtype=np.float32), corners


def patch_labels(mask: np.ndarray, corners, patch: int = PATCH, minimum: int = 16):
    """Whether each patch covers enough marked defect to be called defective.

    A patch that clips the very edge of a defect is not a useful training
    example in either direction, so the threshold is a count of marked pixels
    and it is stated here instead of being buried in the training loop.
    """
    binary = np.asarray(mask) > 0
    if binary.ndim == 3:
        binary = binary.any(axis=2)
    return np.asarray(
        [
            binary[row : row + patch, col : col + patch].sum() >= minimum
            for row, col in corners
        ],
        dtype=bool,
    )
