"""Try the LLM on 20 val sentences: see the answers, time per call, and the full-run cost."""

import argparse
import time

from ade.config import load_config
from ade.models.llm import LLMClassifier, parse_label
from ade.prepare import load_splits

# USD per 1M tokens. Prices change: check Google's official pricing page before running.
PRICE_IN = 1.50
PRICE_OUT = 7.50


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("-n", type=int, default=20)
    args = parser.parse_args()

    cfg = load_config(args.config)
    splits, _ = load_splits(cfg.data)
    val = splits["val"]
    sample = val.groupby("label").sample(args.n // 2, random_state=0)

    clf = LLMClassifier(cfg.llm)
    start = time.time()
    for row in sample.itertuples():
        result = clf._ask(row.text)
        answer = "" if result is None else result["text"]
        pred = parse_label(answer) if result else None
        mark = "OK" if pred == row.label else "XX"
        print(f"{mark} gold={row.label} pred={pred}  {row.text[:70]}")
        print(f"   -> {answer[:150]!r}")
    seconds = time.time() - start

    u = clf.usage
    print(f"\nusage: {u}")
    print(f"served models: {clf.served_models}")
    if u["calls"] == 0:
        print("Everything came from the cache; no new calls, so nothing to estimate.")
        return
    n_total = len(splits["val"]) + len(splits["test"])
    avg_in = u["input_tokens"] / u["calls"]
    avg_out = u["output_tokens"] / u["calls"]
    per_call = seconds / u["calls"]
    cost = n_total * (avg_in * PRICE_IN + avg_out * PRICE_OUT) / 1e6
    hours = n_total * per_call / 3600
    print(f"Per sentence: input {avg_in:.0f}, output {avg_out:.0f} tokens, {per_call:.1f} s")
    print(f"Full evaluation of {n_total} sentences: about ${cost:.2f}, about {hours:.1f} hours")


if __name__ == "__main__":
    main()
