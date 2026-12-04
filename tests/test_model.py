"""Checks every model version must pass before it is released."""
import json
import time
from pathlib import Path

import onnxruntime as ort
import pytest
from datasets import load_dataset
from huggingface_hub import hf_hub_download

from src.predict import LeafClassifier, load_config, poor_light, ROOT

CFG = load_config()
GATE = json.loads((ROOT / "quality_gate.json").read_text())


@pytest.fixture(scope="session")
def clf():
    if "YOUR_HF_USERNAME" in CFG["model_repo"]:
        pytest.fail("Edit model_config.json first: replace YOUR_HF_USERNAME with your Hugging Face user name.")
    return LeafClassifier.from_config()


@pytest.fixture(scope="session")
def golden():
    """The fixed test photos (never used for training)."""
    ds = load_dataset(GATE["test_dataset"], split="test")
    names = ds.features["labels"].names
    return [r["image"] for r in ds], [names[r["labels"]] for r in ds]


def accuracy(clf, images, truth):
    preds = [p["label"] for p in clf.predict(images)]
    return sum(p == t for p, t in zip(preds, truth)) / len(truth)


def test_model_works(clf, golden):
    """The model loads, gives known labels with confidences from 0 to 1, and its browser copy (ONNX) agrees."""
    images, _ = golden
    for p in clf.predict(images[:3]):
        assert p["label"] in clf.labels
        assert 0.0 <= p["confidence"] <= 1.0
    try:
        onnx_path = hf_hub_download(CFG["model_repo"], "onnx/model.onnx", revision=CFG.get("revision", "main"))
    except Exception:
        pytest.fail("No browser copy: onnx/model.onnx is missing for this version. Re-run the publish step in the notebook.")
    x = clf.processor(images=[im.convert("RGB") for im in images[:8]], return_tensors="np")["pixel_values"]
    onnx_pred = ort.InferenceSession(onnx_path).run(None, {"pixel_values": x})[0].argmax(-1)
    torch_pred = clf.predict_proba(images[:8]).argmax(-1).numpy()
    assert (onnx_pred == torch_pred).all(), "The browser copy (onnx/model.onnx) gives different answers from the model"


def test_accuracy(clf, golden):
    """Accuracy on the test photos must reach the agreed minimum."""
    acc = accuracy(clf, *golden)
    print(f"accuracy on test photos: {acc:.3f}")
    Path(ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "accuracy.json").write_text(json.dumps({"accuracy": acc, "model": CFG}, indent=2))
    assert acc >= GATE["min_accuracy"], f"Accuracy {acc:.3f} is below the minimum {GATE['min_accuracy']}"


def test_speed(clf, golden):
    """One photo must be classified fast enough on an ordinary computer (no GPU)."""
    images, _ = golden
    clf.predict(images[0])                       # warm up
    t0 = time.perf_counter()
    for im in images[:20]:
        clf.predict(im)
    ms = (time.perf_counter() - t0) / 20 * 1000
    print(f"time per photo: {ms:.0f} ms")
    assert ms <= GATE["max_ms_per_photo"], f"Too slow: {ms:.0f} ms per photo"


def test_poor_light(clf, golden):
    """Accuracy on darker, blurrier photos. Switched off while min_accuracy_poor_light is 0."""
    images, truth = golden
    acc = accuracy(clf, [poor_light(im) for im in images], truth)
    print(f"accuracy on poor-light photos: {acc:.3f}")
    assert acc >= GATE["min_accuracy_poor_light"], \
        f"Poor-light accuracy {acc:.3f} is below the minimum {GATE['min_accuracy_poor_light']}"
