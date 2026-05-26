from __future__ import annotations

import argparse
import shutil
from collections import Counter, defaultdict
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_NAMES = {0: "healthy", 2: "red", 3: "purple"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Root containing YOLO txt dataset.")
    parser.add_argument("--output", required=True, help="ImageFolder-style output root.")
    parser.add_argument("--classes", nargs="+", type=int, default=[0, 2, 3])
    parser.add_argument("--priority", nargs="+", type=int, default=[2, 3, 0])
    parser.add_argument("--copy", action="store_true", help="Copy files instead of symlinking.")
    return parser.parse_args()


def find_split_dirs(source: Path) -> dict[str, Path]:
    result = {}
    for split in ["train", "val", "test"]:
        matches = [p for p in source.rglob(split) if (p / "images").is_dir() and (p / "labels").is_dir()]
        if matches:
            result[split] = matches[0]
    missing = {"train", "val", "test"} - set(result)
    if missing:
        raise FileNotFoundError(f"Missing split directories: {sorted(missing)} under {source}")
    return result


def read_yolo_classes(label_path: Path) -> set[int]:
    classes = set()
    if not label_path.exists():
        return classes
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if parts:
            classes.add(int(float(parts[0])))
    return classes


def choose_label(classes: set[int], wanted: set[int], priority: list[int]) -> int | None:
    hits = classes & wanted
    if not hits:
        return None
    for cls in priority:
        if cls in hits:
            return cls
    return sorted(hits)[0]


def link_or_copy(src: Path, dst: Path, copy: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def main() -> None:
    args = parse_args()
    source = Path(args.source)
    output = Path(args.output)
    split_dirs = find_split_dirs(source)
    wanted = set(args.classes)
    names = {cls: DEFAULT_NAMES.get(cls, f"class_{cls}") for cls in wanted}
    summary = defaultdict(Counter)

    for split, split_dir in split_dirs.items():
        images_dir = split_dir / "images"
        labels_dir = split_dir / "labels"
        for image_path in images_dir.iterdir():
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            label_path = labels_dir / f"{image_path.stem}.txt"
            chosen = choose_label(read_yolo_classes(label_path), wanted, args.priority)
            if chosen is None:
                continue
            class_name = names[chosen]
            dst = output / split / class_name / image_path.name
            link_or_copy(image_path, dst, args.copy)
            summary[split][class_name] += 1

    for split in ["train", "val", "test"]:
        print(split, dict(summary[split]))


if __name__ == "__main__":
    main()

