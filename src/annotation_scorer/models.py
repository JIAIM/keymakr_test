"""Data model shared by loaders, matching and scoring."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from annotation_scorer.geometry import BBox, bbox_to_mask

POLY = "poly"
BBOX = "bBox"


@dataclass(eq=False)
class AnnotatedObject:
    """One annotated object. Polygons carry a mask, boxes carry coordinates."""

    nm: str
    cls: str
    shape: str
    attributes: dict[str, Any] = field(default_factory=dict)
    bbox: BBox | None = None
    mask: np.ndarray | None = None

    def to_mask(self, width: int, height: int) -> np.ndarray:
        """Boolean mask of the object; boxes are rasterized on demand."""
        if self.mask is not None:
            return self.mask
        return bbox_to_mask(self.bbox, width, height)


@dataclass(eq=False)
class Frame:
    """One annotated image: frame-level attributes and its objects."""

    file: str
    width: int
    height: int
    attributes: dict[str, Any]
    objects: list[AnnotatedObject]


@dataclass(eq=False)
class Match:
    """A ground-truth object paired with an annotator's object."""

    gt: AnnotatedObject
    pred: AnnotatedObject
    iou: float
    # Another candidate above the threshold competed for gt or pred.
    ambiguous: bool = False

    @property
    def class_ok(self) -> bool:
        return self.gt.cls == self.pred.cls


@dataclass(eq=False)
class MatchResult:
    """Outcome of matching two frames: pairs, missed (FN) and extra (FP) objects."""

    matches: list[Match]
    false_negatives: list[AnnotatedObject]
    false_positives: list[AnnotatedObject]


@dataclass(eq=False)
class AttributeMismatch:
    """A checked attribute whose annotator value differs from the ground truth.

    For frame attributes gt_nm and pred_nm are None. A wrong class is reported
    with name "class".
    """

    gt_nm: str | None
    pred_nm: str | None
    name: str
    expected: Any
    actual: Any


@dataclass(eq=False)
class AttributeReport:
    """How many checked attributes are correct, and which ones are not."""

    correct: int
    total: int
    mismatches: list[AttributeMismatch]

    @property
    def score(self) -> float:
        """Share of correct attributes; 1.0 when nothing was checked."""
        return self.correct / self.total if self.total else 1.0


@dataclass(eq=False)
class ScoreResult:
    """Final score with all its components."""

    score: float
    geometry: float
    attributes: AttributeReport
    matching: MatchResult
