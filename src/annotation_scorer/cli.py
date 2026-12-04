"""Command line: python -m annotation_scorer GROUND_TRUTH_JSON ANNOTATION_JSON."""

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

from annotation_scorer.loaders import load_frame
from annotation_scorer.matching import CROSS_CLASS_THRESHOLD, MATCH_THRESHOLD
from annotation_scorer.report import format_text, render_overlay, to_dict
from annotation_scorer.scoring import W_GEOMETRY, score_frames


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="annotation_scorer",
        description="Score an image annotation against the ground truth on a 0..100 scale.",
    )
    parser.add_argument("ground_truth", type=Path, help="ground-truth JSON")
    parser.add_argument("annotation", type=Path, help="annotator JSON")
    parser.add_argument(
        "--masks",
        type=Path,
        help="ground-truth masks directory (default: <file>.images/<frame> next to the JSON)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="source image for the overlay (default: looked up next to the "
        "ground-truth JSON and one level up)",
    )
    parser.add_argument(
        "--no-image", action="store_true", help="do not render the overlay"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("reports"),
        help="output directory (default: reports)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=MATCH_THRESHOLD,
        help=f"min IoU to match objects of the same class (default: {MATCH_THRESHOLD})",
    )
    parser.add_argument(
        "--cross-class-threshold",
        type=float,
        default=CROSS_CLASS_THRESHOLD,
        help=f"min IoU to match objects of different classes (default: {CROSS_CLASS_THRESHOLD})",
    )
    parser.add_argument(
        "--w-geometry",
        type=float,
        default=W_GEOMETRY,
        help=f"weight of geometry G; attributes get 1 - w (default: {W_GEOMETRY})",
    )
    parser.add_argument(
        "--scale", type=int, default=2, help="overlay upscale factor (default: 2)"
    )
    return parser


def find_image(json_path: Path, file: str) -> Path | None:
    for directory in (json_path.parent, json_path.parent.parent):
        if (directory / file).is_file():
            return directory / file
    return None


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 <= args.w_geometry <= 1:
        parser.error(f"--w-geometry must be in [0, 1], got {args.w_geometry}")
    if args.scale < 1:
        parser.error(f"--scale must be >= 1, got {args.scale}")

    settings = {
        "threshold": args.threshold,
        "cross_class_threshold": args.cross_class_threshold,
        "w_geometry": args.w_geometry,
        "w_attributes": 1 - args.w_geometry,
    }
    try:
        gt = load_frame(args.ground_truth, args.masks)
        pred = load_frame(args.annotation)
        scored = score_frames(gt, pred, **settings)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    stem = Path(gt.file).stem
    report_path = args.out / f"{stem}.report.json"
    report_path.write_text(
        json.dumps(to_dict(scored, settings), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(format_text(scored))
    print(f"\nReport:  {report_path}")

    if args.no_image:
        return 0
    image_path = args.image or find_image(args.ground_truth, gt.file)
    if image_path is None:
        print("Overlay skipped: source image not found, pass --image", file=sys.stderr)
        return 0
    try:
        with Image.open(image_path) as image:
            overlay = render_overlay(image, gt, scored, args.scale)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    overlay_path = args.out / f"{stem}.overlay.png"
    overlay.save(overlay_path)
    print(f"Overlay: {overlay_path}")
    return 0
