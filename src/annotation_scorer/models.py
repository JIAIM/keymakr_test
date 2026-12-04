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
