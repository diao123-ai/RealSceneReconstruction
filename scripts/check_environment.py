from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from reconstruction.config import load_config
from reconstruction.environment import check_environment, print_environment_table
from reconstruction.logger import setup_logger


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scene01.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    setup_logger("environment", config.logs_dir / "00_environment.log")
    result = check_environment(config)
    print_environment_table(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
