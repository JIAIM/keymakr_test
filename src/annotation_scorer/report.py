"""Text, JSON and image reports for a ScoreResult."""

from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from annotation_scorer.models import AnnotatedObject, Frame, Match, ScoreResult

GT_COLOR = (0, 200, 0)
PRED_COLOR = (230, 30, 30)
MISSED_COLOR = (255, 200, 0)
EXTRA_COLOR = (255, 0, 255)
GT_FILL_ALPHA = 0.35
LABEL_BG = (30, 30, 30)
LABEL_FG = (255, 255, 255)
PANEL_BG = (255, 255, 255)
PANEL_FG = (20, 20, 20)
JSON_DIGITS = 4

Box = tuple[int, int, int, int]


def sorted_matches(scored: ScoreResult) -> list[Match]:
    """Matches in ground-truth nm order; their 1-based index is the pair number."""
    return sorted(scored.matching.matches, key=lambda m: _nm_key(m.gt.nm))


# --- text and JSON ---


def summary_lines(scored: ScoreResult) -> list[str]:
    """Plain ASCII lines shared by the console output and the image panel."""
    result, attrs = scored.matching, scored.attributes
    tp, fp, fn = (
        len(result.matches),
        len(result.false_positives),
        len(result.false_negatives),
    )
    lines = [
        f"Score: {scored.score:.2f} / 100",
        f"Geometry G:   {scored.geometry:.3f}  (TP {tp}, FP {fp}, FN {fn})",
        f"Attributes A: {attrs.score:.3f}  ({attrs.correct}/{attrs.total} correct)",
        "",
        "Pairs (ground truth <-> annotator):",
    ]
    for i, m in enumerate(sorted_matches(scored), 1):
        cls = m.gt.cls if m.class_ok else f"{m.gt.cls} -> {m.pred.cls} (wrong class)"
        flag = "  (ambiguous)" if m.ambiguous else ""
        lines.append(f"  #{i} {m.gt.nm} <-> {m.pred.nm}  {cls}  IoU {m.iou:.3f}{flag}")
    if not result.matches:
        lines.append("  none")

    lines.append("Missed (FN): " + (_objects_text(result.false_negatives) or "none"))
    lines.append("Extra (FP):  " + (_objects_text(result.false_positives) or "none"))

    lines.append("Attribute errors:")
    for m in attrs.mismatches:
        where = "frame" if m.gt_nm is None else f"{m.gt_nm} <-> {m.pred_nm}"
        lines.append(f"  {where} {m.name}: expected {m.expected!r}, got {m.actual!r}")
    if not attrs.mismatches:
        lines.append("  none")
    return lines


def format_text(scored: ScoreResult) -> str:
    return "\n".join(summary_lines(scored))


def to_dict(
    scored: ScoreResult, settings: dict[str, Any] | None = None
) -> dict[str, Any]:
    """JSON-serializable report with every component of the score.

    Floats are rounded to JSON_DIGITS decimal places.
    """
    result, attrs = scored.matching, scored.attributes
    report = {
        "score": scored.score,
        "geometry": scored.geometry,
        "attributes": {
            "score": attrs.score,
            "correct": attrs.correct,
            "total": attrs.total,
        },
        "counts": {
            "tp": len(result.matches),
            "fp": len(result.false_positives),
            "fn": len(result.false_negatives),
            "class_errors": sum(not m.class_ok for m in result.matches),
        },
        "matches": [
            {
                "id": i,
                "gt_nm": m.gt.nm,
                "pred_nm": m.pred.nm,
                "gt_class": m.gt.cls,
                "pred_class": m.pred.cls,
                "iou": m.iou,
                "class_ok": m.class_ok,
                "ambiguous": m.ambiguous,
            }
            for i, m in enumerate(sorted_matches(scored), 1)
        ],
        "false_negatives": [
            {"nm": o.nm, "class": o.cls} for o in result.false_negatives
        ],
        "false_positives": [
            {"nm": o.nm, "class": o.cls} for o in result.false_positives
        ],
        "attribute_mismatches": [
            {
                "gt_nm": m.gt_nm,
                "pred_nm": m.pred_nm,
                "name": m.name,
                "expected": m.expected,
                "actual": m.actual,
            }
            for m in attrs.mismatches
        ],
        "settings": settings or {},
    }
    return _round_floats(report)


def _round_floats(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, JSON_DIGITS)
    if isinstance(value, dict):
        return {k: _round_floats(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_round_floats(v) for v in value]
    return value


# --- image ---


def render_overlay(
    image: Image.Image, gt: Frame, scored: ScoreResult, scale: int = 2
) -> Image.Image:
    """Source image with ground truth (green fill + outline), annotator (red outline),
    pair labels with IoU, missed and extra objects framed, and a summary panel.
    """
    if image.size != (gt.width, gt.height):
        raise ValueError(
            f"image size {image.size} does not match frame size {(gt.width, gt.height)}"
        )
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")

    width, height = gt.width, gt.height
    result = scored.matching

    def mask_of(obj: AnnotatedObject) -> np.ndarray:
        mask = obj.to_mask(width, height)
        return mask.repeat(scale, axis=0).repeat(scale, axis=1)

    resized = image.convert("RGB").resize(
        (width * scale, height * scale), Image.BICUBIC
    )
    canvas = np.asarray(resized, dtype=float)
    for obj in [m.gt for m in result.matches] + result.false_negatives:
        mask = mask_of(obj)
        canvas[mask] = (
            canvas[mask] * (1 - GT_FILL_ALPHA) + np.array(GT_COLOR) * GT_FILL_ALPHA
        )
        canvas[_outline(mask, scale)] = GT_COLOR
    for obj in [m.pred for m in result.matches] + result.false_positives:
        canvas[_outline(mask_of(obj), scale)] = PRED_COLOR

    picture = Image.fromarray(canvas.astype(np.uint8))
    draw = ImageDraw.Draw(picture)
    font = _font(7 * scale)
    placed: list[Box] = []

    for i, m in enumerate(sorted_matches(scored), 1):
        mask = mask_of(m.gt) | mask_of(m.pred)
        text = f"#{i} {m.iou:.2f}" + ("" if m.class_ok else " class!")
        _label(
            draw, _bounds(mask), text, font, LABEL_BG, LABEL_FG, placed, _anchor(mask)
        )

    for objects, color, title in (
        (result.false_negatives, MISSED_COLOR, "MISSED"),
        (result.false_positives, EXTRA_COLOR, "EXTRA"),
    ):
        for obj in objects:
            box = _bounds(mask_of(obj))
            if box is None:
                continue
            pad = 3 * scale
            box = (box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad)
            draw.rectangle(box, outline=color, width=scale)
            _label(draw, box, f"{title} {obj.cls}", font, color, (0, 0, 0), placed)

    return _with_panel(picture, scored, scale)


def _with_panel(picture: Image.Image, scored: ScoreResult, scale: int) -> Image.Image:
    font = _font(8 * scale)
    title_font = _font(11 * scale)
    legend = [
        (GT_COLOR, "ground truth"),
        (PRED_COLOR, "annotator"),
        (MISSED_COLOR, "missed (FN)"),
        (EXTRA_COLOR, "extra (FP)"),
    ]
    lines = summary_lines(scored)
    margin, line_h = 10 * scale, int(11 * scale)
    swatch = 7 * scale

    measure = ImageDraw.Draw(picture)
    text_w = max(
        measure.textlength(line, font=font) for line in lines[1:] + ["Legend:"]
    )
    panel_w = (
        int(max(text_w, measure.textlength(lines[0], font=title_font))) + 2 * margin
    )
    panel_h = margin * 2 + line_h * (len(lines) + len(legend) + 3)

    out = Image.new(
        "RGB", (picture.width + panel_w, max(picture.height, panel_h)), PANEL_BG
    )
    out.paste(picture, (0, 0))
    draw = ImageDraw.Draw(out)
    x, y = picture.width + margin, margin

    draw.text((x, y), lines[0], fill=PANEL_FG, font=title_font)
    y += line_h * 2
    for line in lines[1:]:
        draw.text((x, y), line, fill=PANEL_FG, font=font)
        y += line_h
    y += line_h
    draw.text((x, y), "Legend:", fill=PANEL_FG, font=font)
    y += line_h
    for color, text in legend:
        draw.rectangle((x, y + 2, x + swatch, y + 2 + swatch), fill=color)
        draw.text((x + swatch + 4 * scale, y), text, fill=PANEL_FG, font=font)
        y += line_h
    return out


def _label(
    draw: ImageDraw.ImageDraw,
    box: Box | None,
    text: str,
    font: ImageFont.FreeTypeFont,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    placed: list[Box],
    anchor: tuple[int, int, int] | None = None,
) -> None:
    """Draw a text tag next to box, avoiding tags placed earlier when possible.

    anchor (x, top, bottom) is a column of the object itself; tags centred
    above or below it come first, so long diagonal objects get a tag on the
    object rather than at a far corner of their bounding box.
    """
    if box is None:
        return
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    pad = 2
    w, h = right - left + 2 * pad, bottom - top + 2 * pad
    img_w, img_h = draw.im.size
    candidates = []
    if anchor is not None:
        ax, a_top, a_bottom = anchor
        candidates += [(ax - w // 2, a_top - h - 1), (ax - w // 2, a_bottom + 1)]
    candidates += [
        (box[0], box[1] - h - 1),  # above, left-aligned
        (box[2] - w, box[1] - h - 1),  # above, right-aligned
        (box[2] + 1, box[1]),  # right
        (box[0] - w - 1, box[1]),  # left
        (box[0], box[3] + 1),  # below, left-aligned
        (box[2] - w, box[3] + 1),  # below, right-aligned
    ]
    rects = [
        (x, y, x + w, y + h)
        for x, y in (
            (min(max(cx, 0), img_w - w), min(max(cy, 0), img_h - h))
            for cx, cy in candidates
        )
    ]
    rect = next((r for r in rects if not any(_overlap(r, p) for p in placed)), rects[0])
    placed.append(rect)
    draw.rectangle(rect, fill=bg)
    draw.text((rect[0] + pad - left, rect[1] + pad - top), text, fill=fg, font=font)


def _outline(mask: np.ndarray, width: int) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, iterations=width)


def _bounds(mask: np.ndarray) -> Box | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _anchor(mask: np.ndarray) -> tuple[int, int, int] | None:
    """(x, top, bottom) of the object's column nearest to its horizontal middle."""
    columns = np.flatnonzero(mask.any(axis=0))
    if len(columns) == 0:
        return None
    middle = (columns[0] + columns[-1]) / 2
    x = int(columns[np.abs(columns - middle).argmin()])
    rows = np.flatnonzero(mask[:, x])
    return x, int(rows[0]), int(rows[-1])


def _overlap(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _objects_text(objects: list[AnnotatedObject]) -> str:
    return ", ".join(
        f"{o.cls} {o.nm}" for o in sorted(objects, key=lambda o: _nm_key(o.nm))
    )


def _nm_key(nm: str) -> tuple:
    # "0.10" sorts after "0.9"; non-numeric parts sort after numeric ones.
    return tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in nm.split("."))
