"""Command-line entry point: ade <command> <config> [--set key=value ...]"""

import argparse

from ade.config import load_config
from ade.prepare import prepare


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ade", description="ADE detection project")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="split the data and write the manifest")
    p.add_argument("config", help="path to a config file, e.g. configs/base.yaml")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a setting; repeatable, e.g. --set data.seed=7",
    )

    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.overrides)

    if args.command == "prepare":
        prepare(cfg.data)


if __name__ == "__main__":
    main()
