"""Put the test scores of several runs into one comparison table."""

import json
from pathlib import Path


def _fmt(m: dict, key: str) -> str:
    """A value with its confidence interval, e.g. 0.664 (0.633–0.692)."""
    value = f"{m[key]:.3f}"
    ci = m.get("ci95", {}).get(key)
    return f"{value} ({ci[0]:.3f}–{ci[1]:.3f})" if ci else value


def load_run(run_dir: Path) -> dict | None:
    """Read one run's scores and environment; None if it is not a run or uses an old format."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text())
    if "thresholds" not in metrics:
        return None
    env = json.loads((run_dir / "env.json").read_text())
    return {"run": run_dir.name, "metrics": metrics, "env": env}


def compare(run_dirs: list[Path], threshold: str = "val_tuned") -> str:
    runs, skipped = [], []
    for d in sorted(run_dirs):
        r = load_run(d)
        if r is None:
            skipped.append(d.name)
        else:
            runs.append(r)

    lines = [
        "| run | threshold | precision (95% CI) | recall (95% CI) | F1 (95% CI) | FP | FN |",
        "|---|---|---|---|---|---|---|",
    ]

    for r in runs:
        # Runs without a tuned threshold (e.g. an LLM that answers 0/1) fall back to "fixed"
        used = threshold if threshold in r["metrics"]["thresholds"] else "fixed"
        m = r["metrics"]["test"][used]
        t = r["metrics"]["thresholds"][used]
        t_text = f"{t:.3f}" if used == threshold else f"{t:.3f} (fixed)"
        lines.append(
            f"| {r['run']} | {t_text} | {_fmt(m, 'precision')} | {_fmt(m, 'recall')} "
            f"| {_fmt(m, 'f1')} | {m['fp']} | {m['fn']} |"
        )

    if len({r["env"]["test_ids_sha256"] for r in runs}) > 1:
        lines += ["", "> WARNING: runs used different test sets; do not compare them directly."]
    if skipped:
        lines += ["", f"Skipped (not a run, or old format): {', '.join(skipped)}"]
    return "\n".join(lines) + "\n"
