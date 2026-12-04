"""Rasterization and IoU for polygons and bounding boxes.

Pixel convention (matches the ground-truth masks): pixel (row, col) belongs
to a shape if the point (col + 1, row + 1) lies inside it. For a box this
means x1 < col + 1 <= x2 and y1 < row + 1 <= y2.
"""

from collections.abc import Sequence

import numpy as np

BBox = tuple[float, float, float, float]  # (x1, y1, x2, y2)

SAMPLE_OFFSET = 1.0


def rasterize_polygon(points: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    """Rasterize a single polygon ring into a boolean mask of shape (height, width).

    Uses the even-odd rule. Parts of the polygon outside the frame are clipped.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"polygon must be a list of [x, y] points, got shape {pts.shape}")
    if len(pts) < 3:
        raise ValueError(f"polygon needs at least 3 points, got {len(pts)}")

    mask = np.zeros((height, width), dtype=bool)

    # Only sample pixels inside the polygon's bounding box.
    (x_min, y_min), (x_max, y_max) = pts.min(axis=0), pts.max(axis=0)
    col0 = max(int(np.ceil(x_min - SAMPLE_OFFSET)), 0)
    col1 = min(int(np.floor(x_max - SAMPLE_OFFSET)), width - 1)
    row0 = max(int(np.ceil(y_min - SAMPLE_OFFSET)), 0)
    row1 = min(int(np.floor(y_max - SAMPLE_OFFSET)), height - 1)
    if col0 > col1 or row0 > row1:
        return mask

    xs, ys = np.meshgrid(
        np.arange(col0, col1 + 1) + SAMPLE_OFFSET,
        np.arange(row0, row1 + 1) + SAMPLE_OFFSET,
    )
    inside = np.zeros(xs.shape, dtype=bool)
    # Cast a ray to the left and count edge crossings. The half-open tests
    # (ya >= y) and (x_cross < x) make boundaries behave like the box rule above.
    for (xa, ya), (xb, yb) in zip(pts, np.roll(pts, -1, axis=0)):
        if ya == yb:
            continue
        crosses = (ya >= ys) != (yb >= ys)
        x_cross = xa + (ys - ya) * (xb - xa) / (yb - ya)
        inside ^= crosses & (x_cross < xs)

    mask[row0 : row1 + 1, col0 : col1 + 1] = inside
    return mask


def bbox_to_mask(bbox: BBox, width: int, height: int) -> np.ndarray:
    """Rasterize a bounding box into a boolean mask of shape (height, width)."""
    x1, y1, x2, y2 = bbox
    xs = np.arange(width) + SAMPLE_OFFSET
    ys = np.arange(height) + SAMPLE_OFFSET
    return ((ys > y1) & (ys <= y2))[:, None] & ((xs > x1) & (xs <= x2))[None, :]


def iou_masks(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks of the same shape. Two empty masks give 0.0."""
    if a.shape != b.shape:
        raise ValueError(f"mask shapes differ: {a.shape} vs {b.shape}")
    union = np.count_nonzero(a | b)
    if union == 0:
        return 0.0
    return np.count_nonzero(a & b) / union


def check_bbox(a: BBox) -> bool:
    """Validate bbox size and data"""
    if len(a) == 4:
        x1, y1, x2, y2 = a
        if x1 < x2 and y1 < y2:
            return True
    return False

def square_bbox(a:BBox) -> float:
    """Calculate bbox square"""
    if not check_bbox(a):
        raise ValueError("Invalid bbox: expected x1 < x2 and y1 < y2")
    return (a[2]-a[0])*(a[3]-a[1])
        

def iou_bboxes(a: BBox, b: BBox) -> float:
    """IoU of two boxes computed analytically from their coordinates.

    Boxes are (x1, y1, x2, y2) with x1 < x2 and y1 < y2; otherwise ValueError.
    Boxes that only touch or do not overlap give 0.0.
    """
    if not check_bbox(a) or not check_bbox(b):
        raise ValueError("Invalid bbox: expected x1 < x2 and y1 < y2")
    
    left = max(a[0],b[0])
    top = max(a[1],b[1])
    right = min(a[2],b[2])
    bottom  = min(a[3],b[3])
    
    height = bottom - top
    lenght = right - left
    
    if height <= 0 or lenght <= 0:
        return 0.0
    
    s_intersection = height * lenght
    s_union = square_bbox(a) + square_bbox(b) - s_intersection
    
    iou = s_intersection/s_union 
    
    return iou
    
    