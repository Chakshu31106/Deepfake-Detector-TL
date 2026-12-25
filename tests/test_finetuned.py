import numpy as np
import pytest

pytest.importorskip("timm")

from detector.finetuned import CKPT_PATH, FineTunedClassifier  # noqa: E402


@pytest.mark.skipif(not CKPT_PATH.exists(), reason="fine-tuned weights not present")
def test_predict_shape_and_range():
    clf = FineTunedClassifier(device="cpu")
    imgs = [np.random.randint(0, 255, (200, 200, 3), np.uint8) for _ in range(3)]
    p = clf.predict(imgs)
    assert p.shape == (3,)
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.skipif(not CKPT_PATH.exists(), reason="fine-tuned weights not present")
def test_deterministic_and_empty():
    clf = FineTunedClassifier(device="cpu")
    img = np.random.randint(0, 255, (180, 180, 3), np.uint8)
    assert clf.predict_one(img) == pytest.approx(clf.predict_one(img))
    assert clf.predict([]).shape == (0,)
