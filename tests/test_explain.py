import numpy as np
import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from detector.explain import GradCAM  # noqa: E402
from detector.finetuned import FineTunedClassifier  # noqa: E402


@pytest.fixture(scope="module")
def clf(tmp_path_factory):
    """A classifier with random weights: enough to test shapes and plumbing, not accuracy."""
    path = tmp_path_factory.mktemp("w") / "random.pt"
    torch.save(timm.create_model("efficientnet_b0", pretrained=False, num_classes=1).state_dict(), path)
    return FineTunedClassifier(ckpt_path=path, device="cpu")


def test_heatmap_shape_and_range(clf):
    crop = np.random.randint(0, 255, (300, 260, 3), np.uint8)
    hm = GradCAM(clf).heatmap(crop)
    assert hm.shape == (300, 260)
    assert hm.min() >= 0.0 and hm.max() <= 1.0
    assert not np.isnan(hm).any()


def test_overlay_is_image_and_cleans_up_hooks(clf):
    crop = np.random.randint(0, 255, (200, 200, 3), np.uint8)
    cam = GradCAM(clf)
    overlay, hm = cam.overlay(crop)
    assert overlay.shape == crop.shape and overlay.dtype == np.uint8
    assert len(clf.model.bn2._forward_hooks) == 0
    assert clf.predict([crop]).shape == (1,)      # normal inference still works afterwards
