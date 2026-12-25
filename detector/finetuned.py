"""Fine-tuned EfficientNet-B0 deepfake classifier (trained on FaceForensics++, see notebooks/)."""
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms as T

CKPT_PATH = Path(__file__).parent / "assets" / "effb0_v2_best.pt"
SAVE_SIZE = 320      # crops were saved at 320x320 during training-data extraction
ZOOM_EVAL = 0.65     # share of the saved crop kept at inference (same as the training recipe)
SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def _pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class FineTunedClassifier:
    """Same interface as DeepfakeClassifier: predict(list of RGB crops) -> P(fake)."""

    face_fraction = 0.40   # face box height / crop height, as used when the training crops were saved

    def __init__(self, ckpt_path: Path = CKPT_PATH, device: Optional[str] = None):
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(f"Fine-tuned weights not found at {ckpt_path}")
        self.device = device or _pick_device()
        self.model = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1)
        self.model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        self.model.to(self.device).eval()
        self.tf = T.Compose([T.Resize((SIZE, SIZE)), T.ToTensor(), T.Normalize(MEAN, STD)])

    def _prepare(self, rgb: np.ndarray) -> torch.Tensor:
        img = cv2.resize(rgb, (SAVE_SIZE, SAVE_SIZE), interpolation=cv2.INTER_AREA)
        pil = Image.fromarray(img)
        s = int(SAVE_SIZE * ZOOM_EVAL)
        x1 = (SAVE_SIZE - s) // 2
        return self.tf(pil.crop((x1, x1, x1 + s, x1 + s)))

    def predict(self, images: Sequence[np.ndarray], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(images), batch_size):
            x = torch.stack([self._prepare(im) for im in images[i:i + batch_size]]).to(self.device)
            with torch.inference_mode():
                out.append(torch.sigmoid(self.model(x)).float().cpu())
        return torch.cat(out).numpy().ravel().astype(np.float32) if out else np.zeros(0, np.float32)

    def predict_one(self, image: np.ndarray) -> float:
        return float(self.predict([image])[0])
