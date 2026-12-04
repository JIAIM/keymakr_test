"""Load an annotation JSON (and, for ground truth, its masks) into a Frame.

The JSON is a two-element list: [meta, geometry]. `meta` holds the frame
attributes and the list of objects (nm, type, shape); `geometry` holds the
coordinates and object attributes keyed by the same nm. A polygon is taken from
its `path` when present, otherwise from the mask file `<masks_dir>/<nm>.png`.
"""

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from annotation_scorer.geometry import rasterize_polygon, validate_bbox
from annotation_scorer.models import BBOX, POLY, AnnotatedObject, Frame


class AnnotationFormatError(ValueError):
    """Annotation files do not match the expected format."""


def default_masks_dir(json_path: Path, meta: dict[str, Any]) -> Path:
    """`road.jpg.json` with original_frame 1 -> `road.jpg.images/00001`."""
    return json_path.parent / f"{meta['file']}.images" / f"{meta['original_frame']:05d}"


def load_frame(json_path: str | Path, masks_dir: str | Path | None = None) -> Frame:
    """Load one annotated frame. `masks_dir` defaults to `default_masks_dir`."""
    json_path = Path(json_path)
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise AnnotationFormatError(f"{json_path}: invalid JSON: {e}") from e
    if not (isinstance(data, list) and len(data) == 2):
        raise AnnotationFormatError(f"{json_path}: expected a [meta, geometry] list")
    meta, geometry = data

    try:
        width, height = meta["width"], meta["height"]
        infos = _index_by_nm(meta["objects"], "meta")
        geoms = _index_by_nm(geometry["objects"], "geometry")
    except (KeyError, ValueError) as e:
        raise AnnotationFormatError(f"{json_path}: {_describe(e)}") from e

    if infos.keys() != geoms.keys():
        raise AnnotationFormatError(
            f"{json_path}: objects only in meta: {sorted(infos.keys() - geoms.keys())}, "
            f"only in geometry: {sorted(geoms.keys() - infos.keys())}"
        )

    if masks_dir is not None:
        masks_dir = Path(masks_dir)
    elif "file" in meta and "original_frame" in meta:
        masks_dir = default_masks_dir(json_path, meta)

    objects = []
    for nm, info in infos.items():
        try:
            objects.append(_load_object(info, geoms[nm], width, height, masks_dir))
        except (KeyError, ValueError) as e:
            raise AnnotationFormatError(
                f"{json_path}: object {nm}: {_describe(e)}"
            ) from e

    return Frame(
        file=meta.get("file", json_path.name),
        width=width,
        height=height,
        attributes=meta.get("attributes") or {},
        objects=objects,
    )


def _index_by_nm(
    objects: list[dict[str, Any]], section: str
) -> dict[str, dict[str, Any]]:
    indexed = {}
    for obj in objects:
        nm = obj["nm"]
        if nm in indexed:
            raise ValueError(f"duplicate nm {nm!r} in {section}")
        indexed[nm] = obj
    return indexed


def _load_object(
    info: dict[str, Any],
    geom: dict[str, Any],
    width: int,
    height: int,
    masks_dir: Path | None,
) -> AnnotatedObject:
    nm, shape = info["nm"], info["shape"]
    obj = AnnotatedObject(
        nm=nm, cls=info["type"], shape=shape, attributes=geom.get("attributes") or {}
    )

    if shape == BBOX:
        obj.bbox = (geom["x1"], geom["y1"], geom["x2"], geom["y2"])
        validate_bbox(obj.bbox)
    elif shape == POLY:
        if "path" in geom:
            obj.mask = _rasterize_path(geom["path"], width, height, nm)
        elif masks_dir is None:
            raise ValueError("polygon has no path and no masks directory is known")
        else:
            obj.mask = _read_mask(masks_dir / f"{nm}.png", width, height)
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return obj


def _rasterize_path(path: list, width: int, height: int, nm: str) -> np.ndarray:
    if not path:
        raise ValueError("empty path")
    if len(path) > 1:
        warnings.warn(
            f"object {nm}: path has {len(path)} rings, using their union", stacklevel=2
        )
    mask = np.zeros((height, width), dtype=bool)
    for ring in path:
        mask |= rasterize_polygon(ring, width, height)
    return mask


def _read_mask(path: Path, width: int, height: int) -> np.ndarray:
    if not path.is_file():
        raise ValueError(f"mask file not found: {path}")
    with Image.open(path) as image:
        pixels = np.array(image)
    if pixels.ndim != 2:
        raise ValueError(
            f"{path}: expected a single-channel mask, got shape {pixels.shape}"
        )
    if pixels.shape != (height, width):
        raise ValueError(
            f"{path}: mask size {pixels.shape[::-1]} != frame size {(width, height)}"
        )
    return pixels > 0


def _describe(e: Exception) -> str:
    return f"missing field {e}" if isinstance(e, KeyError) else str(e)
