import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from annotation_scorer.geometry import (
    bbox_area,
    bbox_to_mask,
    iou_bboxes,
    iou_masks,
    rasterize_polygon,
    validate_bbox,
)

DATA = Path(__file__).resolve().parent.parent / "data"
W, H = 20, 15


def rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


# --- rasterize_polygon ---


def test_square_covers_expected_pixels():
    mask = rasterize_polygon(rect(1, 1, 5, 5), W, H)
    expected = np.zeros((H, W), dtype=bool)
    expected[1:5, 1:5] = True
    assert np.array_equal(mask, expected)


@pytest.mark.parametrize("box", [(1, 1, 5, 5), (2.3, 1.7, 9.6, 8.2), (0, 0, 20, 15)])
def test_rect_polygon_matches_bbox_mask(box):
    assert np.array_equal(rasterize_polygon(rect(*box), W, H), bbox_to_mask(box, W, H))


def test_vertex_order_does_not_matter():
    tri = [[1.2, 1.5], [17.8, 3.1], [6.4, 13.9]]
    assert np.array_equal(
        rasterize_polygon(tri, W, H), rasterize_polygon(tri[::-1], W, H)
    )


def test_triangle_pixel_count_close_to_area():
    tri = [[0, 0], [200, 0], [0, 150]]
    mask = rasterize_polygon(tri, 200, 150)
    assert mask.sum() == pytest.approx(200 * 150 / 2, rel=0.02)


def test_concave_polygon_leaves_notch_empty():
    # L-shape: 10x10 square without its top-right 5x5 quarter.
    l_shape = [[0, 0], [5, 0], [5, 5], [10, 5], [10, 10], [0, 10]]
    mask = rasterize_polygon(l_shape, W, H)
    assert mask[0:5, 0:5].all()
    assert not mask[0:5, 5:10].any()
    assert mask[5:10, 0:10].all()
    assert mask.sum() == 75


def test_polygon_partially_outside_is_clipped():
    mask = rasterize_polygon(rect(-5, -5, 3, 3), W, H)
    assert mask.shape == (H, W)
    assert mask.sum() == 9


def test_polygon_fully_outside_is_empty():
    assert not rasterize_polygon(rect(50, 50, 60, 60), W, H).any()


@pytest.mark.parametrize(
    "points", [[[1, 1], [5, 5]], [1, 2, 3], [[1, 1, 1], [2, 2, 2], [3, 3, 3]]]
)
def test_invalid_polygon_raises(points):
    with pytest.raises(ValueError):
        rasterize_polygon(points, W, H)


# --- bbox_to_mask ---


@pytest.mark.skipif(not DATA.exists(), reason="data/ not available")
@pytest.mark.parametrize("nm", ["0.5", "0.6"])
def test_bbox_mask_matches_ground_truth_pixel_exact(nm):
    frame = json.loads((DATA / "ground_truth/road.jpg.json").read_text())
    obj = next(o for o in frame[1]["objects"] if o["nm"] == nm)
    gt = np.array(Image.open(DATA / f"ground_truth/road.jpg.images/00001/{nm}.png")) > 0
    h, w = gt.shape
    mask = bbox_to_mask((obj["x1"], obj["y1"], obj["x2"], obj["y2"]), w, h)
    assert np.array_equal(mask, gt)


# --- iou_masks ---


def test_iou_masks_identical():
    m = bbox_to_mask((1, 1, 5, 5), W, H)
    assert iou_masks(m, m) == 1.0


def test_iou_masks_disjoint():
    assert (
        iou_masks(
            bbox_to_mask((0, 0, 4, 4), W, H), bbox_to_mask((10, 10, 14, 14), W, H)
        )
        == 0.0
    )


def test_iou_masks_half_overlap():
    a = bbox_to_mask((0, 0, 4, 4), W, H)
    b = bbox_to_mask((2, 0, 6, 4), W, H)
    assert iou_masks(a, b) == pytest.approx(1 / 3)


def test_iou_masks_both_empty():
    empty = np.zeros((H, W), dtype=bool)
    assert iou_masks(empty, empty) == 0.0


def test_iou_masks_shape_mismatch_raises():
    with pytest.raises(ValueError):
        iou_masks(np.zeros((H, W), dtype=bool), np.zeros((W, H), dtype=bool))


# --- iou_bboxes ---


def test_iou_bboxes_identical():
    assert iou_bboxes((1.5, 2.5, 7.25, 9.0), (1.5, 2.5, 7.25, 9.0)) == pytest.approx(
        1.0
    )


def test_iou_bboxes_disjoint():
    assert iou_bboxes((0, 0, 4, 4), (10, 10, 14, 14)) == 0.0


def test_iou_bboxes_touching_edges():
    assert iou_bboxes((0, 0, 4, 4), (4, 0, 8, 4)) == 0.0


def test_iou_bboxes_half_overlap():
    assert iou_bboxes((0, 0, 4, 4), (2, 0, 6, 4)) == pytest.approx(1 / 3)


def test_iou_bboxes_contained():
    assert iou_bboxes((0, 0, 10, 10), (2, 2, 7, 7)) == pytest.approx(25 / 100)


def test_iou_bboxes_symmetric():
    a, b = (1.1, 2.2, 8.3, 6.4), (3.5, 0.7, 9.9, 5.2)
    assert iou_bboxes(a, b) == pytest.approx(iou_bboxes(b, a))


def test_iou_bboxes_real_signs():
    # Ground truth sign 0.5 vs annotator sign 0.7 (the box includes the pole).
    gt = (732.2734375, 402.03125, 759.8984375, 431.03125)
    pred = (734.1953125, 400.4765625, 757.9296875, 468.7421875)
    assert iou_bboxes(gt, pred) == pytest.approx(0.39715, abs=1e-4)


def test_iou_bboxes_close_to_mask_iou():
    a, b = (12.3, 20.8, 61.7, 55.1), (30.4, 10.2, 80.9, 48.6)
    via_masks = iou_masks(bbox_to_mask(a, 100, 70), bbox_to_mask(b, 100, 70))
    assert iou_bboxes(a, b) == pytest.approx(via_masks, abs=0.02)


@pytest.mark.parametrize(
    "bad", [(5, 0, 5, 4), (5, 0, 1, 4), (0, 4, 4, 4), (0, 4, 4, 0)]
)
def test_iou_bboxes_invalid_box_raises(bad):
    with pytest.raises(ValueError):
        iou_bboxes(bad, (0, 0, 4, 4))
    with pytest.raises(ValueError):
        iou_bboxes((0, 0, 4, 4), bad)


# --- validate_bbox / bbox_area ---


@pytest.mark.parametrize("box", [(0, 0, 4, 4), (1.5, 2.25, 1.75, 9.0), (-3, -2, -1, 0)])
def test_validate_bbox_accepts_valid(box):
    validate_bbox(box)


@pytest.mark.parametrize(
    "bad",
    [
        (5, 0, 5, 4),  # zero width
        (5, 0, 1, 4),  # x1 > x2
        (0, 4, 4, 4),  # zero height
        (0, 4, 4, 0),  # y1 > y2
        (0, 0, 4),  # too few values
        (0, 0, 4, 4, 1),  # too many values
        (0, 0, float("nan"), 4),  # NaN coordinate
    ],
)
def test_validate_bbox_rejects_invalid(bad):
    with pytest.raises(ValueError):
        validate_bbox(bad)


def test_validate_bbox_message_contains_box():
    with pytest.raises(ValueError, match=r"5, 0, 1, 4"):
        validate_bbox((5, 0, 1, 4))


@pytest.mark.parametrize(
    ("box", "area"),
    [
        ((1, 2, 4, 6), 12),
        ((0.5, 0.25, 2.0, 1.25), 1.5),
        ((-3, -2, -1, 0), 4),
    ],
)
def test_bbox_area(box, area):
    assert bbox_area(box) == pytest.approx(area)
