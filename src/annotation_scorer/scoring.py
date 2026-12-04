"""Score an annotation against the ground truth on a 0..100 scale.

score = 100 * (W_GEOMETRY * G + W_ATTRIBUTES * A)

G (geometry) rewards both finding objects and outlining them accurately.
A (attributes) is the share of correct attributes among the checked ones:
frame attributes, object attributes of pairs with the right class, and the
class itself, which counts only as an error (a right class adds nothing).
"""

import math
from typing import Any

from annotation_scorer.matching import match_frame
from annotation_scorer.models import (
    AttributeMismatch,
    AttributeReport,
    Frame,
    MatchResult,
    ScoreResult,
)

W_GEOMETRY = 0.7
W_ATTRIBUTES = 0.3


def geometry_score(result: MatchResult) -> float:
    """G = sum of IoU over matched pairs / (TP + FP + FN).

    Pairs with a wrong class count as TP with their IoU. Missed (FN) and extra
    (FP) objects add 0 to the sum and 1 to the denominator. With no objects on
    either side G is 1.0.
    """
    tp = len(result.matches)
    fn = len(result.false_negatives)
    fp = len(result.false_positives)
    total = tp + fn + fp

    if total == 0:
        return 1.0

    iou_sum = 0

    for match in result.matches:
        iou_sum += match.iou

    return iou_sum / total


def final_score(
    geometry: float,
    attributes: float,
    w_geometry: float = W_GEOMETRY,
    w_attributes: float = W_ATTRIBUTES,
) -> float:
    """100 * (w_geometry * geometry + w_attributes * attributes).

    geometry and attributes must be in [0, 1]; weights must be non-negative
    and sum to 1 (up to floating-point error). Otherwise ValueError.
    """
    if not 0 <= geometry <= 1:
        raise ValueError(f"geometry must be in 0..1, got {geometry}")

    if not 0 <= attributes <= 1:
        raise ValueError(f"attributes must be in 0..1, got {attributes}")

    if w_geometry < 0:
        raise ValueError(f"w_geometry must be >= 0, got {w_geometry}")

    if w_attributes < 0:
        raise ValueError(f"w_attributes must be >= 0, got {w_attributes}")

    if not math.isclose(w_attributes + w_geometry, 1.0):
        raise ValueError(
            f"Sum of weights must be 1 (up to floating-point error), got {w_attributes + w_geometry}"
        )

    return 100 * (w_geometry * geometry + w_attributes * attributes)


def attribute_report(gt: Frame, pred: Frame, result: MatchResult) -> AttributeReport:
    """Compare frame attributes and the attributes of matched objects.

    Only attributes defined in the ground truth are checked; a ground-truth
    value of None means "not defined" and is skipped. Extra annotator attributes
    are ignored; a missing or None annotator value is a mismatch. For a pair
    with a wrong class only the class is counted (one mismatch) and the object
    attributes are not checked. Missed and extra objects are not checked: they
    are already penalized in G.
    """
    correct, total, mismatches = 0, 0, []

    def check(expected: dict[str, Any], actual: dict[str, Any], gt_nm, pred_nm):
        nonlocal correct, total
        for name, value in expected.items():
            if value is None:
                continue
            total += 1
            if _same(value, actual.get(name)):
                correct += 1
            else:
                mismatches.append(
                    AttributeMismatch(gt_nm, pred_nm, name, value, actual.get(name))
                )

    check(gt.attributes, pred.attributes, None, None)
    for match in result.matches:
        if match.class_ok:
            check(
                match.gt.attributes, match.pred.attributes, match.gt.nm, match.pred.nm
            )
        else:
            total += 1
            mismatches.append(
                AttributeMismatch(
                    match.gt.nm, match.pred.nm, "class", match.gt.cls, match.pred.cls
                )
            )

    return AttributeReport(correct=correct, total=total, mismatches=mismatches)


def score_frames(
    gt: Frame,
    pred: Frame,
    w_geometry: float = W_GEOMETRY,
    w_attributes: float = W_ATTRIBUTES,
    **match_options: float,
) -> ScoreResult:
    """Match the frames and compute G, A and the final score."""
    result = match_frame(gt, pred, **match_options)
    geometry = geometry_score(result)
    attributes = attribute_report(gt, pred, result)
    return ScoreResult(
        score=final_score(geometry, attributes.score, w_geometry, w_attributes),
        geometry=geometry,
        attributes=attributes,
        matching=result,
    )


def _same(expected: Any, actual: Any) -> bool:
    # Strict: True must not equal 1, "1" must not equal 1.
    return type(expected) is type(actual) and expected == actual
