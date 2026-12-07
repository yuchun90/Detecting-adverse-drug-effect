"""Command-line entry point: ade <command> <config> [--set key=value ...]"""

import argparse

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

    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    if args.command == "prepare":
        prepare(cfg.data)
    elif args.command == "train":
        train(cfg)


if __name__ == "__main__":
    main()
