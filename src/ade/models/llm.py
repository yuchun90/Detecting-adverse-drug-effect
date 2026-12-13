"""Zero-shot LLM classifier: calls Gemini or GPT through an OpenAI-compatible API."""

import hashlib
import json
import os
import random
import re
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ade.config import LLMConfig

FATAL = {401, 402, 403, 404}
RETRYABLE = {408, 429, 500, 502, 503, 504}


def parse_label(text: str) -> int | None:
    """Find ADR (1) or NON_ADR (0) in the model's answer; None if neither is found."""
    match = re.search(r'"label"\s*:\s*"(ADR|NON_ADR)"', text)
    if match:
        return 1 if match.group(1) == "ADR" else 0
    upper = text.upper()
    if "NON_ADR" in upper:
        return 0
    if re.search(r"\bADR\b", upper):
        return 1
    return None


class Cache:
    """Store every answer in SQLite, so the same question is never paid for twice."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT)")

    def get(self, key: str) -> dict | None:
        row = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict) -> None:
        self.conn.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, json.dumps(value)))
        self.conn.commit()


def openai_complete(cfg: LLMConfig):
    """Build the function that really calls the API. Import openai only when it is needed."""
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv()
    api_key = os.environ.get(cfg.api_key_env)
    if not api_key:
        raise RuntimeError(f"{cfg.api_key_env} is not set. Put it in your .env file.")
    client = OpenAI(api_key=api_key, base_url=cfg.base_url, max_retries=0)

    def complete(messages: list[dict]) -> dict:
        kwargs = {"model": cfg.model, "messages": messages}
        if cfg.temperature is not None:
            kwargs["temperature"] = cfg.temperature
        if cfg.reasoning_effort is not None:
            kwargs["reasoning_effort"] = cfg.reasoning_effort
        resp = client.chat.completions.create(**kwargs)
        usage = resp.usage
        return {
            "text": resp.choices[0].message.content or "",
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "model": getattr(resp, "model", None),  # the model that actually answered
        }

    return complete


class LLMClassifier:
    """Offers the same fit, predict_proba and save as TfidfLR and EncoderClassifier."""

    def __init__(self, cfg: LLMConfig, complete=None):
        self.cfg = cfg
        self.prompt = cfg.prompt_file.read_text(encoding="utf-8").strip()
        self.prompt_sha = hashlib.sha256(self.prompt.encode()).hexdigest()[:12]
        self.cache = Cache(cfg.cache_path)
        self._complete = complete  # a fake one in tests; None means call the real API
        self.usage = {
            "calls": 0,
            "cache_hits": 0,
            "errors": 0,
            "unparsed": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        }
        self.served_models: dict[str, int] = {}  # model that answered -> sentences (incl. cache)

    def _key(self, text: str) -> str:
        """Cache key: model, server, parameters, prompt, sentence. Any change = a new question."""
        c = self.cfg
        parts = [c.model, c.base_url, c.temperature, c.reasoning_effort, self.prompt_sha, text]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def _count_model(self, result: dict) -> None:
        name = str(result.get("model"))
        self.served_models[name] = self.served_models.get(name, 0) + 1

    def _ask(self, text: str) -> dict | None:
        key = self._key(text)
        hit = self.cache.get(key)
        if hit is not None:
            self.usage["cache_hits"] += 1
            self._count_model(hit)
            return hit

        if self._complete is None:
            self._complete = openai_complete(self.cfg)
        messages = [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": f"Sentence: {text}"},
        ]
        delay = 1.0
        for attempt in range(self.cfg.max_retries + 1):
            try:
                result = self._complete(messages)
                break
            except Exception as e:
                status = getattr(e, "status_code", None)
                if status in FATAL:
                    raise RuntimeError(f"LLM API refused the request (HTTP {status}): {e}") from e
                if attempt == self.cfg.max_retries or (
                    status is not None and status not in RETRYABLE
                ):
                    print(f"[llm] giving up after {attempt + 1} tries: {type(e).__name__}: {e}")
                    self.usage["errors"] += 1
                    return None
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)

        self.usage["calls"] += 1
        self.usage["input_tokens"] += result["input_tokens"]
        self.usage["output_tokens"] += result["output_tokens"]
        self.cache.put(key, result)
        self._count_model(result)
        return result

    def fit(self, train: pd.DataFrame, val: pd.DataFrame) -> None:
        """Zero-shot: no training."""

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        probs = []
        for i, text in enumerate(df.text, 1):
            result = self._ask(text)
            if result is None:
                label = 0
            else:
                label = parse_label(result["text"])
                if label is None:
                    self.usage["unparsed"] += 1
                    label = 0
            probs.append(float(label))
            if i % 100 == 0:
                print(f"  [llm] {i}/{len(df)}  {self.usage}")
        return np.array(probs)

    def save(self, run_dir: Path) -> None:
        (run_dir / "prompt.txt").write_text(self.prompt, encoding="utf-8")
        summary = {
            **self.usage,
            "served_models": self.served_models,
            "prompt_sha256_12": self.prompt_sha,
        }
        (run_dir / "llm_usage.json").write_text(json.dumps(summary, indent=2))
