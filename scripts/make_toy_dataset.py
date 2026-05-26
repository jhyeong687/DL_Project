from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter


COLORS = {
    "healthy": (210, 105, 130),
    "red": (220, 45, 55),
    "purple": (128, 64, 150),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/sample")
    parser.add_argument("--images-per-class", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def make_image(base_color: tuple[int, int, int], seed: int) -> Image.Image:
    rng = random.Random(seed)
    img = Image.new("RGB", (180, 180), (245, 205, 190))
    draw = ImageDraw.Draw(img)
    cx, cy = 90 + rng.randint(-4, 4), 95 + rng.randint(-4, 4)
    rx, ry = 42 + rng.randint(-5, 5), 62 + rng.randint(-5, 5)
    jitter = tuple(max(0, min(255, c + rng.randint(-18, 18))) for c in base_color)
    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=jitter)
    draw.arc((cx - rx, cy - ry, cx + rx, cy + ry + 25), 10, 170, fill=(110, 45, 60), width=2)
    for _ in range(18):
        x = rng.randint(cx - rx + 8, cx + rx - 8)
        y = rng.randint(cy - ry + 8, cy + ry - 4)
        dot = tuple(max(0, min(255, c + rng.randint(-30, 30))) for c in jitter)
        draw.ellipse((x, y, x + 2, y + 2), fill=dot)
    return img.filter(ImageFilter.GaussianBlur(radius=0.4))


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output = Path(args.output)
    for split, ratio in [("train", 0.7), ("val", 0.15), ("test", 0.15)]:
        for label in COLORS:
            (output / split / label).mkdir(parents=True, exist_ok=True)
    for label, color in COLORS.items():
        indices = list(range(args.images_per_class))
        rng.shuffle(indices)
        train_cut = int(len(indices) * 0.7)
        val_cut = int(len(indices) * 0.85)
        split_map = {
            "train": indices[:train_cut],
            "val": indices[train_cut:val_cut],
            "test": indices[val_cut:],
        }
        for split, split_indices in split_map.items():
            for idx in split_indices:
                img = make_image(color, args.seed * 1000 + idx)
                img.save(output / split / label / f"{label}_{idx:03d}.png")
    print(f"Wrote toy dataset to {output}")


if __name__ == "__main__":
    main()

