from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))

from tongue_dl.models import build_model
from tongue_dl.utils import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    labels = checkpoint["labels"]
    image_size = checkpoint["image_size"]
    model = build_model(checkpoint["model_name"], len(labels), pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    preprocess = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    def predict(image: Image.Image) -> dict[str, float]:
        if image is None:
            return {}
        x = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().tolist()
        return {label: float(prob) for label, prob in zip(labels, probs)}

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Image(type="pil"),
        outputs=gr.Label(num_top_classes=len(labels)),
        title="Tongue Color Classifier",
        description="Research demo only. Not for medical diagnosis.",
    )
    demo.launch(server_name=args.server_name, server_port=args.server_port)


if __name__ == "__main__":
    main()

