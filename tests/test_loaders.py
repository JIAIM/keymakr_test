import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from annotation_scorer.geometry import rasterize_polygon
from annotation_scorer.loaders import AnnotationFormatError, load_frame

DATA = Path(__file__).resolve().parent.parent / "data"
W, H = 20, 15

needs_data = pytest.mark.skipif(not DATA.exists(), reason="data/ not available")


def write_frame(tmp_path, meta_objects, geom_objects, **meta_extra):
    """Write a minimal annotation JSON for a road.jpg-like frame and return its path."""
    meta = {
        "file": "img.jpg",
        "width": W,
        "height": H,
        "original_frame": 1,
        "attributes": {"weather": "clear"},
        "objects": meta_objects,
        **meta_extra,
    }
    path = tmp_path / "img.jpg.json"
    path.write_text(json.dumps([meta, {"objects": geom_objects}]), encoding="utf-8")
    return path


def write_mask(directory, nm, mask, mode="P"):
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8)).convert(mode).save(directory / f"{nm}.png")


SQUARE = [[1, 1], [6, 1], [6, 6], [1, 6]]
BOX = {"x1": 2.5, "y1": 3.0, "x2": 8.0, "y2": 9.5}


# --- real data ---


@needs_data
def test_ground_truth_real():
    frame = load_frame(DATA / "ground_truth/road.jpg.json")
    assert (frame.width, frame.height) == (1000, 667)
    assert frame.attributes == {"weather": "clear"}
    by_nm = {o.nm: o for o in frame.objects}
    assert len(by_nm) == 8
    assert (
        sorted(o.cls for o in frame.objects)
        == ["car"] * 4 + ["road sign"] * 2 + ["road_barrier"] * 2
    )

    car = by_nm["0.1"]
    assert car.mask.dtype == bool and car.mask.shape == (667, 1000)
    assert car.mask.sum() == 1841
    assert car.attributes == {"oncoming": False}
    assert by_nm["0.4"].attributes == {"oncoming": True}

    sign = by_nm["0.5"]
    assert sign.mask is None
    assert sign.bbox == (732.2734375, 402.03125, 759.8984375, 431.03125)
    assert sign.attributes == {}


@needs_data
def test_annotation_real():
    frame = load_frame(DATA / "annotated/road.jpg.json")
    assert frame.attributes == {"weather": "fog"}
    by_nm = {o.nm: o for o in frame.objects}
    assert set(by_nm) == {"0.1", "0.2", "0.3", "0.5", "0.6", "0.7", "0.8", "0.9"}
    for obj in frame.objects:
        if obj.shape == "poly":
            assert obj.mask.shape == (667, 1000) and obj.mask.any()
        else:
            assert obj.mask is None and obj.bbox is not None
    assert by_nm["0.3"].attributes == {"oncoming": None}
    assert by_nm["0.2"].attributes == {"oncoming": True}


# --- polygons and boxes ---


def test_polygon_from_path(tmp_path):
    path = write_frame(
        tmp_path,
        [{"nm": "1", "type": "car", "shape": "poly"}],
        [{"nm": "1", "path": [SQUARE], "attributes": {"oncoming": False}}],
    )
    obj = load_frame(path).objects[0]
    assert np.array_equal(obj.mask, rasterize_polygon(SQUARE, W, H))
    assert obj.cls == "car" and obj.attributes == {"oncoming": False}


def test_polygon_with_several_rings_warns_and_unions(tmp_path):
    second = [[10, 10], [14, 10], [14, 14], [10, 14]]
    path = write_frame(
        tmp_path,
        [{"nm": "1", "type": "car", "shape": "poly"}],
        [{"nm": "1", "path": [SQUARE, second]}],
    )
    with pytest.warns(UserWarning, match="2 rings"):
        obj = load_frame(path).objects[0]
    expected = rasterize_polygon(SQUARE, W, H) | rasterize_polygon(second, W, H)
    assert np.array_equal(obj.mask, expected)


def test_bbox_object(tmp_path):
    path = write_frame(
        tmp_path,
        [{"nm": "1", "type": "road sign", "shape": "bBox"}],
        [{"nm": "1", **BOX}],
    )
    obj = load_frame(path).objects[0]
    assert obj.bbox == (2.5, 3.0, 8.0, 9.5)
    assert obj.mask is None
    assert obj.attributes == {}


def test_missing_frame_attributes_give_empty_dict(tmp_path):
    path = write_frame(tmp_path, [], [], attributes=None)
    assert load_frame(path).attributes == {}


# --- masks ---


def test_mask_from_default_dir(tmp_path):
    mask = np.zeros((H, W), dtype=bool)
    mask[2:5, 3:9] = True
    write_mask(tmp_path / "img.jpg.images/00001", "1", mask)
    path = write_frame(
        tmp_path, [{"nm": "1", "type": "car", "shape": "poly"}], [{"nm": "1", **BOX}]
    )
    assert np.array_equal(load_frame(path).objects[0].mask, mask)


def test_mask_dir_override(tmp_path):
    mask = np.zeros((H, W), dtype=bool)
    mask[0:3, 0:3] = True
    write_mask(tmp_path / "elsewhere", "1", mask, mode="L")
    path = write_frame(
        tmp_path, [{"nm": "1", "type": "car", "shape": "poly"}], [{"nm": "1", **BOX}]
    )
    assert np.array_equal(
        load_frame(path, masks_dir=tmp_path / "elsewhere").objects[0].mask, mask
    )


def test_missing_mask_names_object(tmp_path):
    path = write_frame(
        tmp_path,
        [{"nm": "0.7", "type": "car", "shape": "poly"}],
        [{"nm": "0.7", **BOX}],
    )
    with pytest.raises(
        AnnotationFormatError, match=r"object 0\.7.*mask file not found"
    ):
        load_frame(path)


def test_mask_size_mismatch(tmp_path):
    write_mask(tmp_path / "img.jpg.images/00001", "1", np.ones((H + 1, W), dtype=bool))
    path = write_frame(
        tmp_path, [{"nm": "1", "type": "car", "shape": "poly"}], [{"nm": "1", **BOX}]
    )
    with pytest.raises(AnnotationFormatError, match="mask size"):
        load_frame(path)


def test_rgb_mask_rejected(tmp_path):
    write_mask(
        tmp_path / "img.jpg.images/00001", "1", np.ones((H, W), dtype=bool), mode="RGB"
    )
    path = write_frame(
        tmp_path, [{"nm": "1", "type": "car", "shape": "poly"}], [{"nm": "1", **BOX}]
    )
    with pytest.raises(AnnotationFormatError, match="single-channel"):
        load_frame(path)


def test_polygon_without_path_and_masks_dir(tmp_path):
    path = write_frame(
        tmp_path, [{"nm": "1", "type": "car", "shape": "poly"}], [{"nm": "1", **BOX}]
    )
    data = json.loads(path.read_text(encoding="utf-8"))
    del data[0]["original_frame"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(AnnotationFormatError, match="no masks directory"):
        load_frame(path)


# --- format errors ---


@pytest.mark.parametrize(
    "box", [{"x1": 8, "y1": 3, "x2": 2, "y2": 9}, {"x1": 2, "y1": 3, "x2": 8, "y2": 3}]
)
def test_invalid_bbox(tmp_path, box):
    path = write_frame(
        tmp_path,
        [{"nm": "1", "type": "road sign", "shape": "bBox"}],
        [{"nm": "1", **box}],
    )
    with pytest.raises(AnnotationFormatError, match="object 1"):
        load_frame(path)


def test_bbox_missing_coordinate(tmp_path):
    box = {k: v for k, v in BOX.items() if k != "y2"}
    path = write_frame(
        tmp_path,
        [{"nm": "1", "type": "road sign", "shape": "bBox"}],
        [{"nm": "1", **box}],
    )
    with pytest.raises(AnnotationFormatError, match="missing field 'y2'"):
        load_frame(path)


def test_unknown_shape(tmp_path):
    path = write_frame(
        tmp_path, [{"nm": "1", "type": "car", "shape": "ellipse"}], [{"nm": "1", **BOX}]
    )
    with pytest.raises(AnnotationFormatError, match="unknown shape"):
        load_frame(path)


def test_invalid_polygon_path(tmp_path):
    path = write_frame(
        tmp_path,
        [{"nm": "1", "type": "car", "shape": "poly"}],
        [{"nm": "1", "path": [[[1, 1], [5, 5]]]}],
    )
    with pytest.raises(AnnotationFormatError, match="at least 3 points"):
        load_frame(path)


def test_object_only_in_meta(tmp_path):
    path = write_frame(
        tmp_path, [{"nm": "1", "type": "road sign", "shape": "bBox"}], []
    )
    with pytest.raises(AnnotationFormatError, match="only in meta: \\['1'\\]"):
        load_frame(path)


def test_object_only_in_geometry(tmp_path):
    path = write_frame(tmp_path, [], [{"nm": "1", **BOX}])
    with pytest.raises(AnnotationFormatError, match="only in geometry: \\['1'\\]"):
        load_frame(path)


def test_duplicate_nm(tmp_path):
    info = {"nm": "1", "type": "road sign", "shape": "bBox"}
    path = write_frame(tmp_path, [info, info], [{"nm": "1", **BOX}])
    with pytest.raises(AnnotationFormatError, match="duplicate nm"):
        load_frame(path)


@pytest.mark.parametrize("content", [{"objects": []}, [{}], [{}, {}, {}]])
def test_not_a_meta_geometry_pair(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(AnnotationFormatError, match=r"\[meta, geometry\]"):
        load_frame(path)


def test_invalid_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("[{", encoding="utf-8")
    with pytest.raises(AnnotationFormatError, match="invalid JSON"):
        load_frame(path)


def test_missing_frame_size(tmp_path):
    path = write_frame(tmp_path, [], [])
    data = json.loads(path.read_text(encoding="utf-8"))
    del data[0]["width"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(AnnotationFormatError, match="missing field 'width'"):
        load_frame(path)
