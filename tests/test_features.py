"""The features have to see a defect and ignore the part."""
from __future__ import annotations

import numpy as np

from mouldline import features


def _plain(rows=230, cols=640, value=0.5):
    return np.full((rows, cols), value, dtype=np.float32)


def test_grey_accepts_colour_and_bytes():
    colour = np.full((10, 10, 3), 128, dtype=np.uint8)
    grey = features.to_grey(colour)
    assert grey.shape == (10, 10)
    assert 0.49 < float(grey.mean()) < 0.51


def test_every_patch_stays_inside_the_image():
    for row, col in features.patch_grid((230, 640)):
        assert 0 <= row <= 230 - features.PATCH
        assert 0 <= col <= 640 - features.PATCH


def test_the_grid_reaches_the_far_edge():
    corners = list(features.patch_grid((230, 640)))
    assert max(r for r, _ in corners) == 230 - features.PATCH
    assert max(c for _, c in corners) == 640 - features.PATCH


def test_a_feature_row_per_patch_and_a_name_per_column():
    matrix, corners = features.describe(_plain())
    assert matrix.shape[0] == len(corners)
    assert matrix.shape[1] == len(features.FEATURE_NAMES)


def test_a_mark_raises_the_contrast_features_where_it_is():
    image = _plain()
    image[100:112, 300:312] = 0.95
    matrix, corners = features.describe(image)
    index = features.FEATURE_NAMES.index("contrast_9")
    on_defect = [
        matrix[i, index]
        for i, (r, c) in enumerate(corners)
        if r <= 100 < r + features.PATCH and c <= 300 < c + features.PATCH
    ]
    elsewhere = [
        matrix[i, index]
        for i, (r, c) in enumerate(corners)
        if not (r <= 112 and 100 < r + features.PATCH and c <= 312 and 300 < c + features.PATCH)
    ]
    assert min(on_defect) > max(elsewhere)


def test_a_patch_clipping_the_edge_of_a_mark_is_not_called_defective():
    mask = np.zeros((230, 640), dtype=bool)
    mask[0:2, 0:2] = True  # four marked pixels, below the threshold
    corners = list(features.patch_grid((230, 640)))
    labels = features.patch_labels(mask, corners)
    assert not labels.any()


def test_a_patch_covering_a_mark_is_called_defective():
    mask = np.zeros((230, 640), dtype=bool)
    mask[70:80, 70:80] = True
    corners = list(features.patch_grid((230, 640)))
    labels = features.patch_labels(mask, corners)
    assert labels.any()


def test_entropy_is_zero_on_a_flat_patch_and_higher_on_noise():
    flat = np.full((64, 64), 0.5, dtype=np.float32)
    noise = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    assert features._entropy(flat) == 0.0
    assert features._entropy(noise) > 3.0
