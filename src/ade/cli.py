"""Command-line entry point: ade <command> <config> [--set key=value ...]"""

import argparse
from pathlib import Path

from ade.compare import compare
from ade.config import load_config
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

    args = parser.parse_args(argv)

    if args.command == "compare":
        table = compare(args.runs, args.threshold)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table)
        print(table)
        return

    cfg = load_config(args.config, args.overrides)

    if args.command == "prepare":
        prepare(cfg.data)
    elif args.command == "train":
        train(cfg)
