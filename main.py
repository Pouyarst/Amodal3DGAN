"""Train Amodal3DGAN on a ZIP or directory of chair volumes."""

import argparse
from pathlib import Path

from train import train


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="Chair train.zip or extracted training folder")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=50, help="Total epochs including warm-up")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--weight", type=float, default=10.0)
    p.add_argument("--device", choices=["auto", "mps", "cuda", "cpu"], default="auto")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(options())
