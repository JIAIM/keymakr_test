from pathlib import Path

import numpy as np
import pytest

from annotation_scorer.loaders import load_frame
from annotation_scorer.matching import assign_pairs, iou_matrix, match_frame, object_iou
from annotation_scorer.models import AnnotatedObject, Frame

DATA = Path(__file__).resolve().parent.parent / "data"
W, H = 100, 100


def box(nm, cls, x1, y1=0, x2=None, y2=10):
    """A box 10 px wide starting at x1 unless x2 is given."""
    return AnnotatedObject(
        nm=nm, cls=cls, shape="bBox", bbox=(x1, y1, x1 + 10 if x2 is None else x2, y2)
    )


def frame(*objects):
    return Frame(file="f.jpg", width=W, height=H, attributes={}, objects=list(objects))


def pairs(result):
    return sorted((m.gt.nm, m.pred.nm) for m in result.matches)


def nms(objects):
    return sorted(o.nm for o in objects)


# Same-size 10x10 boxes shifted along x by s have IoU (10 - s) / (10 + s):
# s=0 -> 1.0, s=2 -> 0.667, s=5 -> 0.333, s=9 -> 0.053.


# --- assign_pairs (Hungarian with threshold) ---


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (2, 0)])
def test_assign_empty_matrix(shape):
    assert assign_pairs(np.zeros(shape), 0.1) == []


def test_assign_all_zero():
    assert assign_pairs(np.zeros((2, 2)), 0.1) == []


def test_assign_diagonal():
    assert assign_pairs(np.eye(3), 0.1) == [(0, 0), (1, 1), (2, 2)]


def test_assign_beats_greedy():
    # Greedy takes (0, 0)=0.60 first and leaves row 1 unmatched.
    # The optimum (0, 1) + (1, 0) = 1.05 matches both.
    iou = np.array([[0.60, 0.55], [0.50, 0.00]])
    assert assign_pairs(iou, 0.1) == [(0, 1), (1, 0)]


def test_assign_drops_pair_below_threshold():
    assert assign_pairs(np.array([[0.05]]), 0.1) == []


def test_assign_drops_forced_pair():
    # The solver always pairs min(rows, cols); the zero pair must not survive.
    assert assign_pairs(np.array([[0.8, 0.0], [0.0, 0.0]]), 0.1) == [(0, 0)]


def test_assign_zeroes_below_threshold_before_solving():
    # Without zeroing, (0, 1) + (1, 0) = 0.51 beats (0, 0) = 0.50, and after
    # dropping (1, 0) only the worse pair (0, 1) = 0.42 would remain.
    iou = np.array([[0.50, 0.42], [0.09, 0.00]])
    assert assign_pairs(iou, 0.1) == [(0, 0)]


def test_assign_keeps_pair_equal_to_threshold():
    assert assign_pairs(np.array([[0.5]]), 0.5) == [(0, 0)]


@pytest.mark.parametrize("threshold", [0, -0.1, 1.01, float("nan")])
def test_assign_rejects_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold must be in"):
        assign_pairs(np.array([[0.5]]), threshold)


def test_assign_rejects_invalid_threshold_on_empty_matrix():
    # The threshold is checked before the early return for an empty matrix.
    with pytest.raises(ValueError, match="threshold must be in"):
        assign_pairs(np.zeros((0, 0)), 0)


def test_assign_accepts_threshold_one():
    assert assign_pairs(np.array([[1.0, 0.99]]), 1) == [(0, 0)]


def test_assign_more_rows_than_cols():
    iou = np.array([[0.2], [0.9], [0.4]])
    assert assign_pairs(iou, 0.1) == [(1, 0)]


def test_assign_more_cols_than_rows():
    iou = np.array([[0.2, 0.3, 0.7]])
    assert assign_pairs(iou, 0.1) == [(0, 2)]


def test_assign_sorted_by_row_with_plain_ints():
    iou = np.array([[0.0, 0.0, 0.9], [0.8, 0.0, 0.0], [0.0, 0.7, 0.0]])
    result = assign_pairs(iou, 0.1)
    assert result == [(0, 2), (1, 0), (2, 1)]
    assert all(type(i) is int and type(j) is int for i, j in result)


def test_assign_does_not_modify_input():
    iou = np.array([[0.50, 0.42], [0.09, 0.00]])
    original = iou.copy()
    assign_pairs(iou, 0.1)
    assert np.array_equal(iou, original)


# --- object_iou / iou_matrix ---


def test_object_iou_boxes():
    assert object_iou(box("a", "car", 0), box("b", "car", 5), W, H) == pytest.approx(
        1 / 3
    )


def test_object_iou_polygon_vs_box_uses_masks():
    mask = np.zeros((H, W), dtype=bool)
    mask[0:10, 0:10] = True
    poly = AnnotatedObject(nm="p", cls="car", shape="poly", mask=mask)
    assert object_iou(poly, box("b", "sign", 5), W, H) == pytest.approx(1 / 3)


def test_iou_matrix_shape_and_values():
    gts = [box("a", "car", 0), box("b", "car", 50)]
    preds = [box("x", "car", 50), box("y", "car", 2), box("z", "car", 80)]
    matrix = iou_matrix(gts, preds, W, H)
    assert matrix.shape == (2, 3)
    assert matrix[0, 1] == pytest.approx(8 / 12)
    assert matrix[1, 0] == pytest.approx(1.0)
    assert matrix[0, 2] == 0.0


def test_iou_matrix_empty():
    assert iou_matrix([], [box("x", "car", 0)], W, H).shape == (0, 1)


# --- match_frame ---


def test_identical_frames():
    objects = [box("1", "car", 0), box("2", "sign", 30), box("3", "car", 60)]
    result = match_frame(frame(*objects), frame(*objects))
    assert pairs(result) == [("1", "1"), ("2", "2"), ("3", "3")]
    assert all(m.iou == pytest.approx(1.0) and m.class_ok for m in result.matches)
    assert result.false_negatives == [] and result.false_positives == []


def test_matches_ignore_nm():
    result = match_frame(frame(box("0.1", "car", 0)), frame(box("0.8", "car", 0)))
    assert pairs(result) == [("0.1", "0.8")]


def test_same_class_low_iou_is_matched():
    result = match_frame(frame(box("g", "car", 0)), frame(box("p", "car", 5)))
    assert pairs(result) == [("g", "p")]
    assert result.matches[0].iou == pytest.approx(1 / 3)


def test_same_class_below_threshold_is_fn_and_fp():
    result = match_frame(frame(box("g", "car", 0)), frame(box("p", "car", 9)))
    assert result.matches == []
    assert nms(result.false_negatives) == ["g"]
    assert nms(result.false_positives) == ["p"]


def test_wrong_class_high_iou_is_matched_with_class_error():
    result = match_frame(frame(box("g", "car", 0)), frame(box("p", "sign", 2)))
    assert pairs(result) == [("g", "p")]
    assert not result.matches[0].class_ok
    assert result.matches[0].iou == pytest.approx(8 / 12)


def test_wrong_class_low_iou_is_fn_and_fp():
    result = match_frame(frame(box("g", "car", 0)), frame(box("p", "sign", 5)))
    assert result.matches == []
    assert nms(result.false_negatives) == ["g"]
    assert nms(result.false_positives) == ["p"]


def test_same_class_wins_over_better_cross_class_overlap():
    # The sign covers the car exactly, but the car-car pair is taken in pass 1.
    gt = frame(box("car", "car", 0))
    pred = frame(box("car", "car", 5), box("sign", "sign", 0))
    result = match_frame(gt, pred)
    assert pairs(result) == [("car", "car")]
    assert nms(result.false_positives) == ["sign"]


def test_objects_matched_in_pass_one_are_not_reused():
    gt = frame(box("car", "car", 0), box("sign", "sign", 50))
    pred = frame(box("car", "car", 0), box("bar", "barrier", 50))
    result = match_frame(gt, pred)
    assert pairs(result) == [("car", "car"), ("sign", "bar")]
    assert [m.class_ok for m in sorted(result.matches, key=lambda m: m.gt.nm)] == [
        True,
        False,
    ]


def test_match_frame_rejects_zero_threshold():
    with pytest.raises(ValueError, match="threshold must be in"):
        match_frame(frame(box("g", "car", 0)), frame(box("p", "car", 50)), threshold=0)


def test_custom_thresholds():
    gt, pred = frame(box("g", "car", 0)), frame(box("p", "sign", 5))
    result = match_frame(gt, pred, cross_class_threshold=0.3)
    assert pairs(result) == [("g", "p")]
    result = match_frame(
        frame(box("g", "car", 0)), frame(box("p", "car", 5)), threshold=0.5
    )
    assert result.matches == []


def test_ambiguous_flag():
    # One annotator box overlaps two ground-truth boxes above the threshold.
    gt = frame(box("a", "car", 0), box("b", "car", 2))
    pred = frame(box("p", "car", 1))
    result = match_frame(gt, pred)
    assert len(result.matches) == 1 and result.matches[0].ambiguous
    assert len(result.false_negatives) == 1


def test_not_ambiguous_when_single_candidate():
    result = match_frame(
        frame(box("a", "car", 0), box("b", "car", 50)), frame(box("p", "car", 1))
    )
    assert pairs(result) == [("a", "p")]
    assert not result.matches[0].ambiguous


def test_empty_frames():
    result = match_frame(frame(), frame())
    assert (
        result.matches == []
        and result.false_negatives == []
        and result.false_positives == []
    )


def test_only_annotator_objects():
    result = match_frame(frame(), frame(box("p", "car", 0)))
    assert nms(result.false_positives) == ["p"] and result.false_negatives == []


def test_frame_size_mismatch():
    other = Frame(file="f.jpg", width=W + 1, height=H, attributes={}, objects=[])
    with pytest.raises(ValueError, match="frame sizes differ"):
        match_frame(frame(), other)


# --- real data ---


@pytest.mark.skipif(not DATA.exists(), reason="data/ not available")
def test_real_data():
    gt = load_frame(DATA / "ground_truth/road.jpg.json")
    pred = load_frame(DATA / "annotated/road.jpg.json")
    result = match_frame(gt, pred)

    assert pairs(result) == [
        ("0.1", "0.3"),
        ("0.2", "0.9"),
        ("0.3", "0.2"),
        ("0.5", "0.7"),
        ("0.6", "0.6"),
        ("0.7", "0.8"),
        ("0.8", "0.1"),
    ]
    assert nms(result.false_negatives) == ["0.4"]
    assert nms(result.false_positives) == ["0.5"]
    assert all(m.class_ok for m in result.matches)
    assert not any(m.ambiguous for m in result.matches)
    ious = {m.gt.nm: m.iou for m in result.matches}
    assert ious["0.1"] == pytest.approx(0.875, abs=1e-3)
    assert ious["0.5"] == pytest.approx(0.397, abs=1e-3)
