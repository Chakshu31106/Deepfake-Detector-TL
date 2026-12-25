"""Grad-CAM heatmaps for the fine-tuned EfficientNet-B0."""
from typing import Tuple

import cv2
import numpy as np
import torch

from detector.finetuned import ZOOM_EVAL


class GradCAM:
    """Which regions of the face crop pushed the 'fake' score up.

    Uses the last feature map of the network (before pooling) and the gradient of the
    fake logit with respect to it. The model only sees the central ZOOM_EVAL part of
    the crop, so the heatmap is placed back into that region of the displayed crop.
    """

    def __init__(self, classifier):
        self.clf = classifier
        self.model = classifier.model
        self.layer = classifier.model.bn2          # 1280-channel map right before global pooling

    def heatmap(self, crop_rgb: np.ndarray) -> np.ndarray:
        """Return a float map in [0, 1] with the same height and width as crop_rgb."""
        x = self.clf._prepare(crop_rgb).unsqueeze(0).to(self.clf.device)
        store = {}

        def hook(_module, _inputs, output):
            output.retain_grad()
            store["a"] = output

        handle = self.layer.register_forward_hook(hook)
        try:
            self.model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logit = self.model(x)[0, 0]
                logit.backward()
        finally:
            handle.remove()
        acts = store["a"]
        weights = acts.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1))[0].detach().float().cpu().numpy()
        self.model.zero_grad(set_to_none=True)

        if cam.max() > 0:
            cam = cam / cam.max()
        h, w = crop_rgb.shape[:2]
        inner_h, inner_w = max(1, int(round(h * ZOOM_EVAL))), max(1, int(round(w * ZOOM_EVAL)))
        inner = cv2.resize(cam, (inner_w, inner_h), interpolation=cv2.INTER_CUBIC)
        full = np.zeros((h, w), np.float32)
        y1, x1 = (h - inner_h) // 2, (w - inner_w) // 2
        full[y1:y1 + inner_h, x1:x1 + inner_w] = np.clip(inner, 0, 1)
        return full

    def overlay(self, crop_rgb: np.ndarray, alpha: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
        """Return (RGB image with the heatmap blended in, the raw heatmap)."""
        cam = self.heatmap(crop_rgb)
        colored = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        mix = (crop_rgb.astype(np.float32) * (1 - alpha * cam[..., None])
               + colored.astype(np.float32) * (alpha * cam[..., None]))
        return np.clip(mix, 0, 255).astype(np.uint8), cam
