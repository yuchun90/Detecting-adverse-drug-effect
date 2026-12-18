"""Command-line entry point: ade <command> <config> [--set key=value ...]"""

import argparse
import json
from pathlib import Path

from ade.calibration import calibrate, format_calibration
from ade.compare import compare
from ade.config import load_config
from ade.pair import format_pair, pair
from ade.prepare import prepare
from ade.train import train


def add_config_args(p: argparse.ArgumentParser) -> None:
    """Arguments every subcommand needs: the config path and --set overrides."""
    p.add_argument("config", help="path to a config file, e.g. configs/base.yaml")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a setting; repeatable, e.g. --set data.seed=7",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ade", description="ADE detection project")
    sub = parser.add_subparsers(dest="command", required=True)
    add_config_args(sub.add_parser("prepare", help="split the data and write the manifest"))
    add_config_args(sub.add_parser("train", help="train and evaluate one model"))

    c = sub.add_parser("compare", help="compare the test scores of several runs")
    c.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. runs/*")
    c.add_argument("--threshold", choices=["fixed", "val_tuned"], default="val_tuned")
    c.add_argument("--out", type=Path, default=Path("reports/results.md"))

    p = sub.add_parser("pair", help="paired comparison of two runs (paired bootstrap)")
    p.add_argument("run_a", type=Path, help="A: put the tunable model here, e.g. PubMedBERT")
    p.add_argument("run_b", type=Path, help="B: e.g. Gemini")
    p.add_argument("--reps", type=int, default=1000, help="number of bootstrap resamples")
    p.add_argument("--out", type=Path, default=None, help="default: reports/pair_<A>_vs_<B>.md")

    k = sub.add_parser("calibrate", help="temperature scaling fitted on val, evaluated on test")
    k.add_argument("run", type=Path, help="run folder, e.g. runs/..._pubmedbert")
    k.add_argument("--bins", type=int, default=10, help="number of bins in the reliability table")
    k.add_argument("--out", type=Path, default=Path("reports/calibration"), help="output folder")

    args = parser.parse_args(argv)

    if args.command == "compare":
        table = compare(args.runs, args.threshold)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table)
        print(table)
        return

    if args.command == "pair":
        text = format_pair(pair(args.run_a, args.run_b, reps=args.reps))
        out = args.out or Path("reports") / f"pair_{args.run_a.name}_vs_{args.run_b.name}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)
        print(text)
        return

    if args.command == "calibrate":
        result = calibrate(args.run, bins=args.bins)
        text = format_calibration(result)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"{args.run.name}.json").write_text(json.dumps(result, indent=2))
        (args.out / f"{args.run.name}.md").write_text(text)
        print(text)
        return

    cfg = load_config(args.config, args.overrides)

    if args.command == "prepare":
        prepare(cfg.data)
    elif args.command == "train":
        train(cfg)
