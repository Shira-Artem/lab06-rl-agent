"""Итоговая оценка на заранее отложенных seed, отдельно от обучения."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import ALGOS, FINAL_SEEDS, RESULTS, episode_rewards, load_model, resolve_model, write_json


def compute_metrics(rewards: list[float]) -> dict:
    values = np.asarray(rewards, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Награды должны быть непустым одномерным массивом конечных чисел.")
    mean = float(values.mean())
    return {
        "episodes": len(values),
        "mean_reward": mean,
        "std_reward": float(values.std(ddof=0)),
        "std_ddof": 0,
        "min_reward": float(values.min()),
        "max_reward": float(values.max()),
        "episode_rewards": values.tolist(),
        "max_reward_episodes": int(np.count_nonzero(values == 500)),
        "threshold": 450,
        "threshold_reached": mean >= 450,
    }


def comparison_table(directory: Path = RESULTS) -> list[dict]:
    rows = []
    for algo in ALGOS:
        path = directory / f"eval_{algo}.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            rows.append(
                {
                    k: data.get(k)
                    for k in (
                        "algo",
                        "run_id",
                        "actual_timesteps",
                        "training_seconds",
                        "episodes",
                        "mean_reward",
                        "std_reward",
                        "min_reward",
                        "max_reward",
                        "max_reward_episodes",
                        "threshold_reached",
                    )
                }
            )
    if rows:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(directory / "comparison.json", rows)
    return rows


def evaluate(algo: str, model_path: str | Path | None = None, seeds=FINAL_SEEDS, output: Path | None = None) -> dict:
    path = resolve_model(algo, model_path)
    model = load_model(algo, path)
    seeds = list(seeds)
    metadata_path = path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    result = {
        "algo": algo,
        "env": "CartPole-v1",
        "deterministic": True,
        "evaluation_seeds": seeds,
        "model": path.relative_to(path.parents[1]).as_posix(),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "run_id": metadata.get("run_id"),
        "training_seed": metadata.get("seed"),
        "actual_timesteps": int(model.num_timesteps),
        "training_seconds": metadata.get("training_seconds"),
        **compute_metrics(episode_rewards(model, seeds)),
    }
    destination = output if output is not None else RESULTS / f"eval_{algo}.json"
    write_json(destination, result)
    comparison_table(destination.parent)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", required=True, choices=ALGOS)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        evaluate(args.algo, args.model, output=args.output)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
