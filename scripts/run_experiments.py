from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--models", nargs="+", default=["baseline_cnn", "resnet50", "mobilenet_v2"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    rows = []
    for model in args.models:
        for augment in [False, True]:
            run_name = f"{model}_{'aug' if augment else 'noaug'}"
            output_dir = root / "reports" / run_name
            cmd = [
                sys.executable,
                str(root / "scripts" / "train.py"),
                "--data-dir",
                args.data_dir,
                "--model",
                model,
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--image-size",
                str(args.image_size),
                "--output-dir",
                str(output_dir),
            ]
            if augment:
                cmd.append("--augment")
            if model == "baseline_cnn":
                cmd.append("--no-pretrained")
            print("Running", " ".join(cmd))
            subprocess.run(cmd, check=True)
            with (output_dir / "metrics.json").open("r", encoding="utf-8") as f:
                metrics = json.load(f)
            rows.append(
                {
                    "run": run_name,
                    "model": model,
                    "augment": augment,
                    "accuracy": metrics["test"]["accuracy"],
                    "macro_f1": metrics["test"]["macro_f1"],
                    "weighted_f1": metrics["test"]["weighted_f1"],
                    "output_dir": str(output_dir),
                }
            )
    summary = pd.DataFrame(rows).sort_values(["macro_f1", "accuracy"], ascending=False)
    summary_path = root / "reports" / "experiment_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(summary)
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()

