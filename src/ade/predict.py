"""Load a deployment bundle; give calibrated probabilities and triage decisions for new text."""

import json
from pathlib import Path

import numpy as np

from ade.calibration import apply_temperature


def decide(prob: float, low: float, high: float) -> str:
    """Three-way triage: below low -> pass, at or above high -> flag, in between -> human review."""
    if prob >= high:
        return "ADR"
    if prob < low:
        return "NOT_ADR"
    return "REVIEW"


class Predictor:
    """For serving: prediction only, no training. The model is loaded once, at creation."""

    def __init__(self, bundle_dir: Path, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.bundle_dir = Path(bundle_dir)
        self.meta = json.loads((self.bundle_dir / "bundle.json").read_text())
        model_dir = self.bundle_dir / self.meta["model_dir"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device).eval()
        self.batch_size = batch_size

    def raw_proba(self, texts: list[str]) -> np.ndarray:
        """Uncalibrated probabilities; must be processed exactly like predict_proba in training."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tokenizer(
                    texts[i : i + self.batch_size],
                    padding=True,
                    truncation=True,
                    max_length=self.meta["max_length"],
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                out.append(self.torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def predict(self, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("every sentence must be a non-empty string")

        prob = apply_temperature(self.raw_proba(texts), self.meta["temperature"])
        low, high = self.meta["triage"]["low"], self.meta["triage"]["high"]
        return [
            {
                "text": t,
                "prob": float(p),
                "decision": decide(p, low, high),
                "label": int(p >= self.meta["threshold"]),
            }
            for t, p in zip(texts, prob, strict=True)
        ]

    @property
    def info(self) -> dict:
        """Which version is serving: source run, commit, and the bounds in use."""
        keys = ("run", "git_commit", "created_at", "temperature", "threshold", "triage")
        return {k: self.meta[k] for k in keys}
