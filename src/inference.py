import argparse
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch

from config import ENCODER, MODEL_PATH, THRESHOLD
from data import get_eval_transform

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():
    model = smp.UnetPlusPlus(
        encoder_name=ENCODER,
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    return model


@torch.no_grad()
def predict(model, image, threshold=THRESHOLD):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = get_eval_transform()(image=rgb)["image"].unsqueeze(0).to(device)
    prob = torch.sigmoid(model(tensor)).squeeze().cpu().numpy()
    mask = (prob > threshold).astype(np.uint8)
    height, width = image.shape[:2]
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def draw_overlay(image, mask):
    overlay = image.copy()
    overlay[mask == 1] = (27, 27, 153)
    return cv2.addWeighted(image, 0.5, overlay, 0.5, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, default=Path("prediction.png"))
    args = parser.parse_args()

    image = cv2.imread(str(args.image))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {args.image}")

    mask = predict(load_model(), image)
    cv2.imwrite(str(args.output), draw_overlay(image, mask))

    print(f"has_tumor={bool(mask.any())} tumor_percentage={mask.mean():.2%}")


if __name__ == "__main__":
    main()
