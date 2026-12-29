"""Thin Kaggle runner — upload it, then run it from a Kaggle notebook cell.

This file is a template, not imported by the package.

    !python runner_notebook.py --repo <github-user>/<repo>

What it does:
  1. clone (or pull) the GitHub repo into /kaggle/working
  2. install requirements.txt (only what's missing / needed)
  3. register the datasets, split them, and train with the given config

The notebook itself contains no model/preprocessing logic — teammates edit on
GitHub and push; Kaggle just executes.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def sh(cmd: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="devPinheiro/dr-hybrid-cnn-transformer-fusion-fix")
    ap.add_argument("--branch", default="main")
    ap.add_argument("--workdir", default="/kaggle/working/dr-hybrid")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--skip-install", action="store_true")
    args = ap.parse_args()

    workdir = Path(args.workdir)
    url = f"https://github.com/{args.repo}.git"
    if (workdir / ".git").exists():
        sh(["git", "-C", str(workdir), "fetch", "origin", args.branch])
        sh(["git", "-C", str(workdir), "checkout", args.branch])
        sh(["git", "-C", str(workdir), "pull", "origin", args.branch])
    else:
        workdir.parent.mkdir(parents=True, exist_ok=True)
        sh(["git", "clone", "--branch", args.branch, url, str(workdir)])

    if not args.skip_install:
        sh([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=workdir)

    sh([sys.executable, "scripts/register_dataset.py", "--datasets", *args.datasets], cwd=workdir)
    sh([sys.executable, "src/train/splits.py", "--config", args.config], cwd=workdir)
    sh([sys.executable, "src/train/train.py", "--config", args.config], cwd=workdir)


if __name__ == "__main__":
    main()
