import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from annotation_scorer.cli import main

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GT = DATA / "ground_truth/road.jpg.json"
PRED = DATA / "annotated/road.jpg.json"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="data/ not available")


def test_writes_report_and_overlay(tmp_path, capsys):
    assert main([str(GT), str(PRED), "--out", str(tmp_path)]) == 0

    report = json.loads((tmp_path / "road.report.json").read_text(encoding="utf-8"))
    assert report["score"] == pytest.approx(42.08, abs=0.05)
    assert report["counts"] == {"tp": 7, "fp": 1, "fn": 1, "class_errors": 0}
    assert report["settings"]["w_attributes"] == 0.3
    assert (tmp_path / "road.overlay.png").is_file()

    out = capsys.readouterr().out
    assert "Score: 42.08 / 100" in out
    assert "Overlay:" in out


def test_no_image(tmp_path):
    assert main([str(GT), str(PRED), "--out", str(tmp_path), "--no-image"]) == 0
    assert (tmp_path / "road.report.json").is_file()
    assert not (tmp_path / "road.overlay.png").exists()


def test_image_not_found_skips_overlay(tmp_path, capsys):
    # A copy of the ground-truth JSON with no road.jpg next to it or one level up.
    gt_copy = tmp_path / "in" / "gt" / "road.jpg.json"
    gt_copy.parent.mkdir(parents=True)
    shutil.copy(GT, gt_copy)
    masks = DATA / "ground_truth/road.jpg.images/00001"
    out_dir = tmp_path / "out"

    assert (
        main([str(gt_copy), str(PRED), "--masks", str(masks), "--out", str(out_dir)])
        == 0
    )
    assert "Overlay skipped" in capsys.readouterr().err
    assert not (out_dir / "road.overlay.png").exists()


def test_explicit_image(tmp_path):
    gt_copy = tmp_path / "road.jpg.json"
    shutil.copy(GT, gt_copy)
    args = [
        str(gt_copy),
        str(PRED),
        "--masks",
        str(DATA / "ground_truth/road.jpg.images/00001"),
    ]
    assert main([*args, "--image", str(DATA / "road.jpg"), "--out", str(tmp_path)]) == 0
    assert (tmp_path / "road.overlay.png").is_file()


def test_custom_weight(tmp_path):
    assert (
        main(
            [
                str(GT),
                str(PRED),
                "--out",
                str(tmp_path),
                "--no-image",
                "--w-geometry",
                "1",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "road.report.json").read_text(encoding="utf-8"))
    assert report["score"] == pytest.approx(100 * report["geometry"], abs=0.01)


def test_missing_file_is_an_error(tmp_path, capsys):
    assert main([str(GT), str(tmp_path / "nope.json"), "--out", str(tmp_path)]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_bad_annotation_is_an_error(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("[{", encoding="utf-8")
    assert main([str(GT), str(bad), "--out", str(tmp_path)]) == 2
    assert "invalid JSON" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args", [["--w-geometry", "1.5"], ["--scale", "0"], ["--threshold", "0"]]
)
def test_invalid_options(tmp_path, args, capsys):
    argv = [str(GT), str(PRED), "--out", str(tmp_path), "--no-image", *args]
    try:
        code = main(argv)
    except SystemExit as e:  # argparse errors
        code = e.code
    assert code == 2


def test_python_m_entry_point():
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "annotation_scorer", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "ground_truth" in proc.stdout
