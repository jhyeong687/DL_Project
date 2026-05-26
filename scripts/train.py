from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch
from sklearn.metrics import classification_report
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from tongue_dl.data import class_weights, load_image_folders
from tongue_dl.evaluate import compute_metrics, plot_confusion_matrix
from tongue_dl.models import build_model
from tongue_dl.utils import get_device, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--model", choices=["baseline_cnn", "resnet50", "mobilenet_v2"], required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, train: bool) -> tuple[float, list[int], list[int]]:
    model.train(train)
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, targets in tqdm(loader, leave=False):
            images = images.to(device)
            targets = targets.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            y_true.extend(targets.detach().cpu().tolist())
            y_pred.extend(preds.detach().cpu().tolist())
    return total_loss / len(loader.dataset), y_true, y_pred


def evaluate_split(model, loader, criterion, device, labels: list[str]) -> dict:
    loss, y_true, y_pred = run_epoch(model, loader, criterion, None, device, train=False)
    metrics = compute_metrics(y_true, y_pred, labels)
    metrics["loss"] = float(loss)
    metrics["classification_report"] = classification_report(
        y_true,
        y_pred,
        target_names=labels,
        output_dict=True,
        zero_division=0,
    )
    return metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_image_folders(args.data_dir, args.image_size, args.augment)
    labels = datasets["train"].classes
    if labels != datasets["val"].classes or labels != datasets["test"].classes:
        raise ValueError("Train/val/test class folders must match.")

    loaders = {
        split: DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(split == "train"),
            num_workers=0,
        )
        for split, ds in datasets.items()
    }

    device = get_device()
    model = build_model(args.model, len(labels), pretrained=not args.no_pretrained).to(device)
    weights = class_weights(datasets["train"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_val_f1 = -1.0
    best_path = output_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss, train_true, train_pred = run_epoch(model, loaders["train"], criterion, optimizer, device, train=True)
        scheduler.step()
        val_metrics = evaluate_split(model, loaders["val"], criterion, device, labels)
        train_metrics = compute_metrics(train_true, train_pred, labels)
        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(row)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            torch.save(
                {
                    "model_name": args.model,
                    "model_state": model.state_dict(),
                    "labels": labels,
                    "image_size": args.image_size,
                    "augment": args.augment,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = evaluate_split(model, loaders["test"], criterion, device, labels)

    save_json(output_dir / "labels.json", {"labels": labels})
    save_json(output_dir / "metrics.json", {"args": vars(args), "labels": labels, "test": test_metrics, "history": history})
    plot_confusion_matrix(test_metrics["confusion_matrix"], labels, output_dir / "confusion_matrix.png")
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"Best checkpoint: {best_path}")
    print(f"Test metrics: accuracy={test_metrics['accuracy']:.4f}, macro_f1={test_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

