from pathlib import Path

import pytest

from annotation_scorer.loaders import load_frame
from annotation_scorer.models import AnnotatedObject, Frame, Match, MatchResult
from annotation_scorer.scoring import (
    attribute_report,
    final_score,
    geometry_score,
    score_frames,
)

DATA = Path(__file__).resolve().parent.parent / "data"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="data/ not available")


def obj(nm, cls="car", **attributes):
    return AnnotatedObject(
        nm=nm, cls=cls, shape="bBox", attributes=attributes, bbox=(0, 0, 1, 1)
    )


def frame(attributes=None, objects=()):
    return Frame(
        file="f.jpg",
        width=10,
        height=10,
        attributes=attributes or {},
        objects=list(objects),
    )


def match(gt, pred, iou=1.0):
    return Match(gt=gt, pred=pred, iou=iou)


def result(matches=(), fn=(), fp=()):
    return MatchResult(
        matches=list(matches), false_negatives=list(fn), false_positives=list(fp)
    )


# --- geometry_score ---


def test_geometry_perfect():
    r = result([match(obj("1"), obj("a")), match(obj("2"), obj("b"))])
    assert geometry_score(r) == pytest.approx(1.0)


def test_geometry_nothing_on_either_side():
    assert geometry_score(result()) == 1.0


def test_geometry_only_missed():
    assert geometry_score(result(fn=[obj("1"), obj("2")])) == 0.0


def test_geometry_only_extra():
    assert geometry_score(result(fp=[obj("a")])) == 0.0


def test_geometry_mixed():
    # (0.8 + 0.6) / (2 TP + 1 FN + 1 FP)
    r = result(
        [match(obj("1"), obj("a"), 0.8), match(obj("2"), obj("b"), 0.6)],
        fn=[obj("3")],
        fp=[obj("c")],
    )
    assert geometry_score(r) == pytest.approx(1.4 / 4)


def test_geometry_wrong_class_counts_its_iou():
    r = result([match(obj("1", "car"), obj("a", "sign"), 0.7)])
    assert geometry_score(r) == pytest.approx(0.7)


def test_geometry_missed_and_extra_cost_the_same():
    tp = match(obj("1"), obj("a"), 0.9)
    assert geometry_score(result([tp], fn=[obj("2")])) == pytest.approx(
        geometry_score(result([tp], fp=[obj("b")]))
    )


# --- final_score ---


@pytest.mark.parametrize(
    ("geometry", "attributes", "expected"),
    [
        (1.0, 1.0, 100.0),
        (0.0, 0.0, 0.0),
        (0.5, 1.0, 65.0),
        (1.0, 0.0, 70.0),
        (0.0, 1.0, 30.0),
    ],
)
def test_final_score_default_weights(geometry, attributes, expected):
    assert final_score(geometry, attributes) == pytest.approx(expected)


def test_final_score_custom_weights():
    assert final_score(0.4, 0.8, w_geometry=0.5, w_attributes=0.5) == pytest.approx(
        60.0
    )


def test_final_score_accepts_float_rounding_in_weights():
    # 0.1 + 0.2 != 0.3 exactly; such weights must still be accepted.
    assert final_score(
        1.0, 1.0, w_geometry=0.1 + 0.6, w_attributes=0.3
    ) == pytest.approx(100.0)


def test_final_score_returns_float():
    assert isinstance(final_score(1, 1), float)


def test_final_score_float_for_int_inputs():
    assert isinstance(final_score(1, 1, w_geometry=1, w_attributes=0), float)


def test_final_score_never_exceeds_100():
    # Weights summing to 1 only up to rounding must not push the score above 100.
    assert final_score(1.0, 1.0, w_geometry=0.7 + 1e-12, w_attributes=0.3) <= 100.0


def test_final_score_error_message_style():
    with pytest.raises(ValueError, match=r"^weights must sum to 1, got 1\.1"):
        final_score(0.5, 0.5, w_geometry=0.7, w_attributes=0.4)
    with pytest.raises(ValueError, match=r"^geometry must be in \[0, 1\], got 1\.5"):
        final_score(1.5, 0.5)


@pytest.mark.parametrize(
    ("w_geometry", "w_attributes"), [(0.7, 0.4), (0.5, 0.4), (1.2, -0.2), (-0.1, 1.1)]
)
def test_final_score_rejects_invalid_weights(w_geometry, w_attributes):
    with pytest.raises(ValueError):
        final_score(0.5, 0.5, w_geometry=w_geometry, w_attributes=w_attributes)


@pytest.mark.parametrize(
    ("geometry", "attributes"), [(-0.1, 0.5), (1.1, 0.5), (0.5, -0.1), (0.5, 1.1)]
)
def test_final_score_rejects_components_out_of_range(geometry, attributes):
    with pytest.raises(ValueError):
        final_score(geometry, attributes)


# --- attribute_report ---


def test_frame_attribute_correct():
    report = attribute_report(
        frame({"weather": "clear"}), frame({"weather": "clear"}), result()
    )
    assert (report.correct, report.total, report.score) == (1, 1, 1.0)
    assert report.mismatches == []


def test_frame_attribute_wrong():
    report = attribute_report(
        frame({"weather": "clear"}), frame({"weather": "fog"}), result()
    )
    assert (report.correct, report.total) == (0, 1)
    [m] = report.mismatches
    assert (m.gt_nm, m.pred_nm, m.name, m.expected, m.actual) == (
        None,
        None,
        "weather",
        "clear",
        "fog",
    )


def test_frame_attribute_missing_in_annotation():
    report = attribute_report(frame({"weather": "clear"}), frame(), result())
    assert (report.correct, report.total) == (0, 1)
    assert report.mismatches[0].actual is None


def test_extra_annotator_attribute_ignored():
    report = attribute_report(
        frame({"weather": "clear"}),
        frame({"weather": "clear", "time": "day"}),
        result(),
    )
    assert (report.correct, report.total) == (1, 1)


def test_ground_truth_none_is_skipped():
    report = attribute_report(
        frame({"weather": None}), frame({"weather": "fog"}), result()
    )
    assert report.total == 0 and report.score == 1.0


def test_object_attribute_correct():
    r = result([match(obj("1", oncoming=False), obj("a", oncoming=False))])
    report = attribute_report(frame(), frame(), r)
    assert (report.correct, report.total) == (1, 1)


def test_object_attribute_wrong():
    r = result([match(obj("1", oncoming=False), obj("a", oncoming=True))])
    report = attribute_report(frame(), frame(), r)
    assert (report.correct, report.total) == (0, 1)
    [m] = report.mismatches
    assert (m.gt_nm, m.pred_nm, m.name, m.expected, m.actual) == (
        "1",
        "a",
        "oncoming",
        False,
        True,
    )


def test_object_attribute_null_is_mismatch():
    r = result([match(obj("1", oncoming=False), obj("a", oncoming=None))])
    report = attribute_report(frame(), frame(), r)
    assert (report.correct, report.total) == (0, 1)


def test_attribute_comparison_is_strict():
    r = result([match(obj("1", oncoming=True), obj("a", oncoming=1))])
    assert attribute_report(frame(), frame(), r).correct == 0


def test_right_class_adds_nothing():
    r = result([match(obj("1", "car"), obj("a", "car"))])
    report = attribute_report(frame(), frame(), r)
    assert report.total == 0 and report.score == 1.0


def test_wrong_class_is_one_mismatch_and_skips_object_attributes():
    r = result(
        [match(obj("1", "car", oncoming=False), obj("a", "sign", oncoming=True))]
    )
    report = attribute_report(frame(), frame(), r)
    assert (report.correct, report.total) == (0, 1)
    [m] = report.mismatches
    assert (m.name, m.expected, m.actual) == ("class", "car", "sign")


def test_missed_and_extra_objects_are_not_checked():
    r = result(fn=[obj("1", oncoming=False)], fp=[obj("a", oncoming=True)])
    report = attribute_report(frame(), frame(), r)
    assert report.total == 0


def test_attribute_counts_combine():
    r = result(
        [
            match(obj("1", oncoming=False), obj("a", oncoming=False)),  # correct
            match(obj("2", oncoming=True), obj("b", oncoming=None)),  # wrong
            match(obj("3", "car", oncoming=True), obj("c", "sign")),  # wrong class
        ]
    )
    report = attribute_report(
        frame({"weather": "clear"}), frame({"weather": "clear"}), r
    )
    assert (report.correct, report.total) == (2, 4)
    assert report.score == pytest.approx(0.5)


# --- real data ---


@needs_data
def test_real_data():
    gt = load_frame(DATA / "ground_truth/road.jpg.json")
    pred = load_frame(DATA / "annotated/road.jpg.json")
    scored = score_frames(gt, pred)

    assert len(scored.matching.matches) == 7
    assert scored.geometry == pytest.approx(0.4939, abs=1e-3)

    report = scored.attributes
    assert (report.correct, report.total) == (1, 4)
    assert sorted(
        (m.gt_nm, m.name, m.actual) for m in report.mismatches if m.gt_nm
    ) == [
        ("0.1", "oncoming", None),
        ("0.3", "oncoming", True),
    ]
    assert any(m.gt_nm is None and m.name == "weather" for m in report.mismatches)

    assert scored.score == pytest.approx(42.08, abs=0.05)
