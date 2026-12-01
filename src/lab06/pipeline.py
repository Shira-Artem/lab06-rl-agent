"""Полный цикл: обучение, итоговая оценка, графики и видео."""

import argparse
from pathlib import Path

from .common import ROOT, load_cfg
from .evaluate import evaluate
from .plot import plot
from .record import record
from .train import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-train", action="store_true", help="Использовать готовые модели из Release.")
    parser.add_argument("--skip-video", action="store_true")
    parser.add_argument("--configs", type=Path, default=ROOT / "configs")
    args = parser.parse_args()
    for algo in ("ppo", "dqn"):
        if not args.skip_train:
            train(load_cfg(args.configs / f"{algo}.yaml"))
        evaluate(algo)
    plot()
    if not args.skip_video:
        for algo in ("ppo", "dqn"):
            record(algo)


if __name__ == "__main__":
    main()
