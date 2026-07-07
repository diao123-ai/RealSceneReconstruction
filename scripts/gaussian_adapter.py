from __future__ import annotations

import argparse


def main() -> int:
    parser = argparse.ArgumentParser(description="Placeholder Gaussian backend adapter.")
    parser.add_argument("--backend", choices=["3dgs", "2dgs"], required=True)
    parser.add_argument("--stage", choices=["train", "render", "export"], required=True)
    parser.parse_args()
    print("Configure gaussian.repo_path and backend train/render/export entries to run a real backend.")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
