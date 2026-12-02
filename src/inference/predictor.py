import base64
import io
import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from src.training.dataset import get_val_test_transform


class BrainTumorPredictor:
    def __init__(self, model_path: str = "models/best.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = smp.UnetPlusPlus(
            encoder_name="resnet50",
            encoder_weights=None,
            in_channels=3,
            classes=1,
        ).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.transform = get_val_test_transform()

    def predict(self, image: Image.Image, threshold: float = 0.5):
        orig_np = np.array(image.convert("RGB"))
        orig_h, orig_w = orig_np.shape[:2]

        transformed = self.transform(image=orig_np)
        input_tensor = transformed["image"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)
            prob = torch.sigmoid(output).squeeze().cpu().numpy()

        mask = (prob > threshold).astype(np.uint8)
        mask_resized = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        tumor_pixels = int(mask_resized.sum())
        total_pixels = orig_h * orig_w
        tumor_percentage = round((tumor_pixels / total_pixels) * 100, 2)

        overlay = orig_np.copy()
        overlay[mask_resized == 1] = [153, 27, 27]
        blended = cv2.addWeighted(orig_np, 0.5, overlay, 0.5, 0)

        annotated_pil = Image.fromarray(blended)
        buffer = io.BytesIO()
        annotated_pil.save(buffer, format="PNG")
        encoded_image = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return {
            "has_tumor": tumor_pixels > 0,
            "tumor_percentage": tumor_percentage,
            "annotated_image": f"data:image/png;base64,{encoded_image}",
        }