import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from annotation_scorer.loaders import load_frame
from annotation_scorer.models import AnnotatedObject, Frame, Match
from annotation_scorer.report import (
    EXTRA_COLOR,
    MISSED_COLOR,
    PRED_COLOR,
    format_text,
    render_overlay,
    sorted_matches,
    to_dict,
)
from annotation_scorer.scoring import score_frames

DATA = Path(__file__).resolve().parent.parent / "data"
W, H = 200, 150


def box(nm, cls, bbox, **attributes):
    return AnnotatedObject(
        nm=nm, cls=cls, shape="bBox", attributes=attributes, bbox=bbox
    )


def frame(attributes, *objects):
    return Frame(
        file="img.jpg", width=W, height=H, attributes=attributes, objects=list(objects)
    )


@pytest.fixture
def scored_pair():
    """One matched car with a wrong attribute, one missed car, one extra sign."""
    gt = frame(
        {"weather": "clear"},
        box("0.1", "car", (20, 40, 60, 80), oncoming=False),
        box("0.2", "car", (140, 40, 180, 80), oncoming=True),
    )
    pred = frame(
        {"weather": "fog"},
        box("0.5", "car", (24, 40, 64, 80), oncoming=True),
        box("0.9", "road sign", (90, 100, 110, 120)),
    )
    return gt, score_frames(gt, pred)


# --- text ---


def test_format_text_summary(scored_pair):
    _, scored = scored_pair
    text = format_text(scored)
    assert f"Score: {scored.score:.2f} / 100" in text
    assert "#1 0.1 <-> 0.5  car  IoU" in text
    assert "Missed (FN): car 0.2" in text
    assert "Extra (FP):  road sign 0.9" in text
    assert "frame weather: expected 'clear', got 'fog'" in text
    assert "0.1 <-> 0.5 oncoming: expected False, got True" in text


def test_format_text_is_ascii(scored_pair):
    format_text(scored_pair[1]).encode("ascii")


def test_format_text_marks_wrong_class_and_empty_sections():
    obj = box("1", "car", (20, 40, 60, 80))
    other = box("2", "truck", (20, 40, 60, 80))
    text = format_text(score_frames(frame({}, obj), frame({}, other)))
    assert "car -> truck (wrong class)" in text
    assert "Missed (FN): none" in text
    assert "Extra (FP):  none" in text


def test_sorted_matches_natural_order():
    def m(nm):
        return Match(
            gt=box(nm, "car", (0, 0, 1, 1)), pred=box("p", "car", (0, 0, 1, 1)), iou=1.0
        )

    scored = score_frames(frame({}), frame({}))
    scored.matching.matches = [m("0.10"), m("0.9"), m("0.2")]
    assert [x.gt.nm for x in sorted_matches(scored)] == ["0.2", "0.9", "0.10"]


# --- JSON ---


def test_to_dict(scored_pair):
    _, scored = scored_pair
    report = to_dict(scored, {"threshold": 0.1})
    json.dumps(report)  # serializable
    assert report["score"] == round(scored.score, 4)
    assert report["counts"] == {"tp": 1, "fp": 1, "fn": 1, "class_errors": 0}
    assert report["matches"][0]["id"] == 1
    assert (report["matches"][0]["gt_nm"], report["matches"][0]["pred_nm"]) == (
        "0.1",
        "0.5",
    )
    assert report["false_negatives"] == [{"nm": "0.2", "class": "car"}]
    assert report["false_positives"] == [{"nm": "0.9", "class": "road sign"}]
    assert report["attributes"]["total"] == 2
    assert len(report["attribute_mismatches"]) == 2
    assert report["settings"] == {"threshold": 0.1}


def test_to_dict_rounds_all_floats(scored_pair):
    _, scored = scored_pair
    report = to_dict(scored, {"w_attributes": 1 - 0.7, "nested": [{"x": 1 / 3}]})

    def floats(value):
        if isinstance(value, float):
            yield value
        elif isinstance(value, dict):
            for v in value.values():
                yield from floats(v)
        elif isinstance(value, list):
            for v in value:
                yield from floats(v)

    assert all(f == round(f, 4) for f in floats(report))
    assert report["settings"] == {"w_attributes": 0.3, "nested": [{"x": 0.3333}]}
    # bool and int values are left alone
    assert report["matches"][0]["class_ok"] is True
    assert report["counts"]["tp"] == 1


# --- image ---


def gray_image():
    return Image.new("RGB", (W, H), (128, 128, 128))


def test_overlay_size_includes_panel(scored_pair):
    gt, scored = scored_pair
    out = render_overlay(gray_image(), gt, scored, scale=2)
    assert out.width > W * 2
    assert out.height >= H * 2


def test_overlay_colors(scored_pair):
    gt, scored = scored_pair
    pixels = np.asarray(render_overlay(gray_image(), gt, scored, scale=2))

    # Inside the matched ground-truth car: gray blended towards green.
    r, g, b = pixels[2 * 60, 2 * 40]
    assert g > r and g > b

    # Bottom edge of the annotator's car (y = 79 px in the source) is red.
    assert tuple(pixels[2 * 79 + 1, 2 * 44]) == PRED_COLOR

    # Missed and extra objects are framed.
    assert np.all(pixels == MISSED_COLOR, axis=-1).any()
    assert np.all(pixels == EXTRA_COLOR, axis=-1).any()


def test_overlay_image_size_mismatch(scored_pair):
    gt, scored = scored_pair
    with pytest.raises(ValueError, match="does not match frame size"):
        render_overlay(Image.new("RGB", (W + 1, H)), gt, scored)


def test_overlay_invalid_scale(scored_pair):
    gt, scored = scored_pair
    with pytest.raises(ValueError, match="scale must be >= 1"):
        render_overlay(gray_image(), gt, scored, scale=0)


@pytest.mark.skipif(not DATA.exists(), reason="data/ not available")
def test_overlay_real_data():
    gt = load_frame(DATA / "ground_truth/road.jpg.json")
    pred = load_frame(DATA / "annotated/road.jpg.json")
    with Image.open(DATA / "road.jpg") as image:
        out = render_overlay(image, gt, score_frames(gt, pred), scale=2)
    assert out.height == 667 * 2
    assert out.width > 1000 * 2
