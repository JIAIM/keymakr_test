"""Match annotator objects to ground-truth objects by IoU.

Pass 1 matches objects within each class with a low threshold: the object is
found, and its IoU already reflects the quality. Pass 2 matches the leftovers
across classes with a high threshold, so only a clearly overlapping object
counts as "found with a wrong class" rather than gluing neighbours together.
"""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from annotation_scorer.geometry import iou_bboxes, iou_masks
from annotation_scorer.models import AnnotatedObject, Frame, Match, MatchResult

MATCH_THRESHOLD = 0.1
CROSS_CLASS_THRESHOLD = 0.5


def object_iou(
    a: AnnotatedObject, b: AnnotatedObject, width: int, height: int
) -> float:
    """IoU of two objects: by coordinates for two boxes, by masks otherwise."""
    if a.bbox is not None and b.bbox is not None:
        return iou_bboxes(a.bbox, b.bbox)
    return iou_masks(a.to_mask(width, height), b.to_mask(width, height))


def iou_matrix(
    gts: Sequence[AnnotatedObject],
    preds: Sequence[AnnotatedObject],
    width: int,
    height: int,
) -> np.ndarray:
    """Matrix of shape (len(gts), len(preds)) with pairwise IoU."""
    matrix = np.zeros((len(gts), len(preds)))
    for i, gt in enumerate(gts):
        for j, pred in enumerate(preds):
            matrix[i, j] = object_iou(gt, pred, width, height)
    return matrix


def assign_pairs(iou: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """One-to-one assignment of rows (ground truth) to columns (annotator).

    Maximizes the total IoU (Hungarian algorithm). Values below `threshold`
    are zeroed before the assignment so they cannot affect it, and pairs below
    `threshold` are dropped after it. A pair with IoU equal to `threshold` is
    kept. Returns (row, col) pairs as plain ints, sorted by row. The input
    matrix is not modified. An empty matrix gives [].
    """
    if not 0 < threshold <= 1:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
    
    if iou.size == 0:
        return []

    matrix = iou.copy()
    matrix[matrix < threshold] = 0
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    pairs = []
    for row, col in zip(rows, cols, strict=True):
        if iou[row, col] >= threshold:
            pairs.append((int(row), int(col)))

    return sorted(pairs)


def match_frame(
    gt: Frame,
    pred: Frame,
    threshold: float = MATCH_THRESHOLD,
    cross_class_threshold: float = CROSS_CLASS_THRESHOLD,
) -> MatchResult:
    """Match pred objects to gt objects: within each class, then across classes."""
    if (gt.width, gt.height) != (pred.width, pred.height):
        raise ValueError(
            f"frame sizes differ: {(gt.width, gt.height)} vs {(pred.width, pred.height)}"
        )

    matches = []
    for cls in sorted({o.cls for o in gt.objects} & {o.cls for o in pred.objects}):
        matches += _match_group(
            [o for o in gt.objects if o.cls == cls],
            [o for o in pred.objects if o.cls == cls],
            threshold,
            gt.width,
            gt.height,
        )

    matched = {id(m.gt) for m in matches} | {id(m.pred) for m in matches}
    gt_left = [o for o in gt.objects if id(o) not in matched]
    pred_left = [o for o in pred.objects if id(o) not in matched]
    matches += _match_group(
        gt_left, pred_left, cross_class_threshold, gt.width, gt.height
    )

    matched = {id(m.gt) for m in matches} | {id(m.pred) for m in matches}
    return MatchResult(
        matches=matches,
        false_negatives=[o for o in gt.objects if id(o) not in matched],
        false_positives=[o for o in pred.objects if id(o) not in matched],
    )


def _match_group(
    gts: list[AnnotatedObject],
    preds: list[AnnotatedObject],
    threshold: float,
    width: int,
    height: int,
) -> list[Match]:
    matrix = iou_matrix(gts, preds, width, height)
    candidates = matrix >= threshold
    return [
        Match(
            gt=gts[row],
            pred=preds[col],
            iou=float(matrix[row, col]),
            ambiguous=bool(candidates[row].sum() > 1 or candidates[:, col].sum() > 1),
        )
        for row, col in assign_pairs(matrix, threshold)
    ]
