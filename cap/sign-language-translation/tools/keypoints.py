"""Convert right-hand JSON keypoints to normalized NPY sequences or inspect NPY files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np


def natural_key(path: Path) -> tuple:
    return tuple((0, int(piece)) if piece.isdecimal() else (1, piece.casefold())
                 for piece in re.split(r"(\d+)", path.name))


def read_frame(path: Path, width: float, height: float) -> np.ndarray:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    people = data.get("people")
    if isinstance(people, list):
        if len(people) != 1:
            raise ValueError(f"Expected exactly one person: {path.name}")
        people = people[0]
    if not isinstance(people, dict) or "hand_right_keypoints_2d" not in people:
        raise ValueError(f"Missing right-hand keypoints: {path.name}")
    points = np.asarray(people["hand_right_keypoints_2d"], dtype=np.float64)
    if points.shape != (63,) or not np.isfinite(points).all():
        raise ValueError(f"Expected 21 finite (x, y, confidence) triples: {path.name}")
    xy = points.reshape(21, 3)[:, :2] / np.array([width, height])
    with np.errstate(over="ignore", invalid="ignore"):
        frame = xy.astype(np.float32).reshape(42)
    if not np.isfinite(frame).all():
        raise ValueError(f"Coordinates cannot be represented as float32: {path.name}")
    return frame


def convert_folder(folder: Path, frames: int = 30, width: float = 1920.0,
                   height: float = 1080.0) -> np.ndarray:
    if frames <= 0 or not np.isfinite([width, height]).all() or width <= 0 or height <= 0:
        raise ValueError("Frame count and image dimensions must be positive and finite")
    if not folder.is_dir():
        raise ValueError(f"Input folder does not exist: {folder}")
    files = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".json"),
                   key=natural_key)
    if len(files) < frames:
        raise ValueError(f"Need {frames} frames, found {len(files)}: {folder.name}")
    return np.stack([read_frame(path, width, height) for path in files[:frames]])


def save_sequence(path: Path, sequence: np.ndarray) -> None:
    if path.suffix.lower() != ".npy":
        raise ValueError("Output filename must end in .npy")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, sequence, allow_pickle=False)


def inspect_sequence(path: Path, frames: int = 30) -> dict:
    array = np.load(path, allow_pickle=False)
    if array.ndim != 2 or array.shape != (frames, 42):
        raise ValueError(f"Expected ({frames}, 42), found {array.shape}: {path.name}")
    if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
        raise ValueError(f"Expected finite numeric coordinates: {path.name}")
    return {"file": str(path), "shape": list(array.shape), "dtype": str(array.dtype),
            "minimum": float(array.min()), "maximum": float(array.max())}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    single = commands.add_parser("convert", help="Convert one folder of frame JSON files")
    single.add_argument("input", type=Path)
    single.add_argument("output", type=Path)
    batch = commands.add_parser("batch", help="Convert NIA_SL_WORD* folders below one directory")
    batch.add_argument("input", type=Path)
    batch.add_argument("output", type=Path)
    batch.add_argument("--view", choices=["ALL", "F", "R", "L", "U", "D"], default="ALL")
    for command in (single, batch):
        command.add_argument("--frames", type=int, default=30)
        command.add_argument("--width", type=float, default=1920.0)
        command.add_argument("--height", type=float, default=1080.0)
    inspect = commands.add_parser("inspect", help="Check one NPY file or NPY files in a directory")
    inspect.add_argument("input", type=Path)
    inspect.add_argument("--frames", type=int, default=30)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "convert":
            array = convert_folder(args.input, args.frames, args.width, args.height)
            save_sequence(args.output, array)
            report = {"converted": 1, "output": str(args.output), "shape": list(array.shape)}
        elif args.command == "batch":
            if not args.input.is_dir():
                raise ValueError(f"Input folder does not exist: {args.input}")
            folders = sorted((p for p in args.input.iterdir()
                              if p.is_dir() and p.name.startswith("NIA_SL_WORD")
                              and (args.view == "ALL" or p.name.endswith("_" + args.view))), key=natural_key)
            if not folders:
                raise ValueError("No matching NIA_SL_WORD folders")
            targets = [(folder, args.output / (folder.name + ".npy")) for folder in folders]
            if any(output.exists() for _, output in targets):
                raise FileExistsError("At least one batch output already exists")
            converted = []
            errors = []
            for folder, output in targets:
                try:
                    save_sequence(output, convert_folder(folder, args.frames, args.width, args.height))
                    converted.append(str(output))
                except (OSError, ValueError, TypeError) as error:
                    errors.append({"folder": str(folder), "error": str(error)})
            report = {"converted": len(converted), "files": converted, "errors": errors}
            print(json.dumps(report, ensure_ascii=True, indent=2))
            return 1 if errors else 0
        else:
            if args.frames <= 0:
                raise ValueError("Frame count must be positive")
            files = sorted(args.input.glob("*.npy"), key=natural_key) if args.input.is_dir() else [args.input]
            if not files:
                raise ValueError("No NPY files found")
            report = {"checked": len(files), "files": [inspect_sequence(p, args.frames) for p in files]}
        print(json.dumps(report, ensure_ascii=True, indent=2))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
