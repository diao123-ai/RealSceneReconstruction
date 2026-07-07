from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from reconstruction.cache_cleanup import scan_cache
from reconstruction.global_config import load_upgrade_config


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe project cache scanner and cleaner.")
    parser.add_argument("--config", default="configs/cleanup.yaml")
    parser.add_argument("--category", choices=["all", "python", "logs", "temp", "build", "editor", "frontend"], default="all")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    config = load_upgrade_config(args.config)
    print(scan_cache(config, args.category, args.apply))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
