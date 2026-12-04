"""Load the leaf model from the Hugging Face Hub and classify photos (used by the tests)."""
import json
from pathlib import Path

import torch
from PIL import ImageEnhance, ImageFilter
from transformers import AutoImageProcessor, AutoModelForImageClassification

ROOT = Path(__file__).resolve().parent.parent


def load_config(path=None):
    return json.loads(Path(path or ROOT / "model_config.json").read_text())


def poor_light(img, brightness=0.35, blur=2):
    """Simulate a photo taken in poor light with a cheap phone: darker and slightly blurred."""
    img = ImageEnhance.Brightness(img.convert("RGB")).enhance(brightness)
    return img.filter(ImageFilter.GaussianBlur(blur))


class LeafClassifier:
    def __init__(self, model_repo, revision="main"):
        # revision = a tag such as "v1": it pins EXACTLY which model version is used
        self.processor = AutoImageProcessor.from_pretrained(model_repo, revision=revision)
        self.model = AutoModelForImageClassification.from_pretrained(model_repo, revision=revision).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    @classmethod
    def from_config(cls, path=None):
        cfg = load_config(path)
        return cls(cfg["model_repo"], cfg.get("revision", "main"))

    @torch.no_grad()
    def predict_proba(self, images, batch_size=32):
        if not isinstance(images, list):
            images = [images]
        out = []
        for i in range(0, len(images), batch_size):
            batch = [im.convert("RGB") for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            out.append(torch.softmax(self.model(**inputs).logits, dim=-1))
        return torch.cat(out)

    def predict(self, images):
        conf, idx = self.predict_proba(images).max(dim=-1)
        return [{"label": self.labels[int(i)], "confidence": float(c)} for c, i in zip(conf, idx)]
