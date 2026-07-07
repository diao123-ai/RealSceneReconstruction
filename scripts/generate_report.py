from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
from reconstruction.config import load_config
from reconstruction.reporting import generate_report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/scene01.yaml")
    args = parser.parse_args()
    report = generate_report(load_config(args.config), initialization=True)
    print(f"Report generated: outputs/reports/reconstruction_report.html ({report['status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
