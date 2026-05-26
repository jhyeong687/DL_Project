from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "scripts"))

from prepare_classification_dataset import choose_label


def test_choose_label_uses_priority():
    assert choose_label({0, 2}, {0, 2, 3}, [2, 3, 0]) == 2


def test_choose_label_skips_unwanted_classes():
    assert choose_label({4, 5}, {0, 2, 3}, [2, 3, 0]) is None

