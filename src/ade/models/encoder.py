"""Fine-tune a Hugging Face encoder (e.g. PubMedBERT) for sentence classification."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from ade.config import EncoderConfig
from ade.metrics import classification_metrics


def set_seed(seed: int) -> None:
    """Python, NumPy and PyTorch each have their own RNG; fix all three."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EncoderClassifier:
    def __init__(self, cfg: EncoderConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        set_seed(seed)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            cfg.model_name, num_labels=2
        ).to(self.device)
        self.collate = DataCollatorWithPadding(self.tokenizer)
        self.history: list[dict] = []

    def _loader(self, df: pd.DataFrame, shuffle: bool, batch_size: int, labels: bool):
        """Tokenize the sentences and wrap them into batches."""
        enc = self.tokenizer(list(df.text), truncation=True, max_length=self.cfg.max_length)
        items = [{k: enc[k][i] for k in enc.keys()} for i in range(len(df))]
        if labels:
            for item, y in zip(items, df.label, strict=True):
                item["labels"] = int(y)
        g = torch.Generator().manual_seed(self.seed)
        return DataLoader(
            items, batch_size=batch_size, shuffle=shuffle, collate_fn=self.collate, generator=g
        )

    @torch.no_grad()
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        self.model.eval()
        out = []
        for batch in self._loader(df, False, self.cfg.eval_batch_size, labels=False):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            logits = self.model(**batch).logits
            out.append(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        cfg = self.cfg
        loader = self._loader(train, True, cfg.batch_size, labels=True)

        # Positives are only ~20%: weight the minority class more
        counts = np.bincount(train.label, minlength=2)
        weights = torch.tensor(len(train) / (2 * counts), dtype=torch.float32, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
        )
        total_steps = len(loader) * cfg.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, int(cfg.warmup_ratio * total_steps), total_steps
        )
        use_amp = self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_f1, best_state, patience_left = -1.0, None, cfg.patience
        for epoch in range(1, cfg.epochs + 1):
            self.model.train()
            total_loss = 0.0
            for step, batch in enumerate(loader, 1):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                labels = batch.pop("labels")
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
                    logits = self.model(**batch).logits
                loss = loss_fn(logits.float(), labels)

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                total_loss += loss.item()

                if step % 50 == 0:
                    print(f"  epoch {epoch}  step {step}/{len(loader)}  loss={loss.item():.4f}")

            val_prob = self.predict_proba(val)
            val_f1 = classification_metrics(val.label, (val_prob >= 0.5).astype(int))["f1"]
            avg_loss = total_loss / len(loader)
            self.history.append({"epoch": epoch, "train_loss": avg_loss, "val_f1": val_f1})
            print(f"epoch {epoch}: train_loss={avg_loss:.4f}  val_f1={val_f1:.3f}")

            if val_f1 > best_f1:
                best_f1, patience_left = val_f1, cfg.patience
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
            else:
                patience_left -= 1
                if patience_left == 0:
                    print(f"early stopping after epoch {epoch}")
                    break

        self.model.load_state_dict(best_state)

    def save(self, run_dir: Path) -> None:
        self.model.save_pretrained(run_dir / "model")
        self.tokenizer.save_pretrained(run_dir / "model")
