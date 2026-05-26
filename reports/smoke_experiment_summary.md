# Smoke Experiment Summary

This report verifies that the project pipeline runs end to end before the full TMC-Tongue dataset is available locally.

## Dataset

- Generated toy tongue-color images with `scripts/make_toy_dataset.py`
- Classes: `healthy`, `red`, `purple`
- Split: train/val/test folder structure compatible with `torchvision.datasets.ImageFolder`
- Purpose: code-path validation only, not scientific model validation

## Results

| Run | Model | Augmentation | Epochs | Test Accuracy | Test Macro F1 |
| --- | --- | --- | ---: | ---: | ---: |
| smoke_baseline | baseline_cnn | no | 3 | 0.5000 | 0.4524 |
| smoke_baseline_aug | baseline_cnn | yes | 3 | 0.3889 | 0.2692 |

## Interpretation

The baseline CNN training, validation checkpointing, test evaluation, JSON/CSV output, and confusion-matrix generation all completed successfully. The toy dataset is intentionally tiny, so the numbers above should only be used as an execution check. The real comparison should be run after downloading `shezhen_datasets1.zip` and converting the YOLO labels with `scripts/prepare_classification_dataset.py`.

## Recommended Full Experiment

Run the following matrix on the real dataset:

| Model | Augmentation |
| --- | --- |
| baseline_cnn | no / yes |
| resnet50 | no / yes |
| mobilenet_v2 | no / yes |

Primary selection metric: validation macro F1. Final reporting metric: test accuracy, macro F1, weighted F1, and confusion matrix.

