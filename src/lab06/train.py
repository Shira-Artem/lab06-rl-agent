"""Обучение одного агента: изолированные логи, модель и полный паспорт запуска."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import yaml
from stable_baselines3.common.callbacks import BaseCallback

from .common import (
    ALGOS,
    MODELS,
    RESULTS,
    ROOT,
    RUNS,
    VALIDATION_SEEDS,
    episode_rewards,
    load_cfg,
    make_env,
    validate_cfg,
    write_json,
)


class ValidationCallback(BaseCallback):
    """Одинаковая детерминированная проверка обоих алгоритмов каждые N шагов."""

    def __init__(self, frequency: int, seeds: list[int], directory: Path, model_dir: Path):
        super().__init__()
        self.frequency, self.seeds = frequency, seeds
        self.directory, self.model_dir = directory, model_dir
        self.history = []
        self.best_mean = -np.inf
        self.last_step = -1
        self.env = make_env()

    def measure(self):
        rewards = episode_rewards(self.model, self.seeds, self.env)
        mean = float(np.mean(rewards))
        self.history.append(
            {
                "timesteps": self.num_timesteps,
                "rewards": rewards,
                "mean_reward": mean,
                "std_reward": float(np.std(rewards)),
            }
        )
        self.logger.record("validation/mean_reward", mean)
        self.logger.record("validation/std_reward", float(np.std(rewards)))
        self.logger.dump(self.num_timesteps)
        if mean > self.best_mean:
            self.best_mean = mean
            self.model.save(self.model_dir / "best_validation.zip")
        self.last_step = self.num_timesteps
        write_json(self.directory / "validation.json", {"seeds": self.seeds, "evaluations": self.history})
        print(f"validation step={self.num_timesteps}: mean={mean:.1f}", flush=True)

    def _on_training_start(self):
        self.measure()

    def _on_step(self) -> bool:
        # Последнюю проверку выполняем после завершающего обновления весов.
        if self.num_timesteps % self.frequency == 0 and self.num_timesteps < self.model._total_timesteps:
            self.measure()
        return True

    def _on_training_end(self):
        if self.last_step != self.num_timesteps:
            self.measure()


def train(
    cfg: dict,
    run_id: str | None = None,
    *,
    runs_dir: Path = RUNS,
    models_dir: Path = MODELS,
    results_dir: Path = RESULTS,
) -> dict:
    validate_cfg(cfg)
    torch.set_num_threads(cfg.get("torch_threads", 1))
    algo = cfg["algo"]
    run_id = run_id or f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    if (
        not run_id
        or Path(run_id).name != run_id
        or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in run_id)
    ):
        raise ValueError("run-id может содержать только буквы, цифры, '-' и '_'.")
    run_dir, model_dir = runs_dir / algo / run_id, models_dir / algo / run_id
    compact_dir = results_dir / "experiments" / algo / run_id
    if run_dir.exists() or model_dir.exists() or compact_dir.exists():
        raise FileExistsError(f"Запуск {run_id} уже существует; выберите другой --run-id.")
    run_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (run_dir / "source").mkdir()
    source_hashes = {}
    for name in ("common.py", "train.py"):
        source = Path(__file__).with_name(name)
        shutil.copyfile(source, run_dir / "source" / name)
        source_hashes[name] = hashlib.sha256(source.read_bytes()).hexdigest()
    env = make_env(monitor_path=run_dir / "episodes")
    callback = ValidationCallback(
        cfg.get("eval_freq", 10000), cfg.get("eval_seeds", list(VALIDATION_SEEDS)), run_dir, model_dir
    )
    try:
        git_sha = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
            ).stdout.strip()
            or None
        )
        metadata = {
            "run_id": run_id,
            "algo": algo,
            "seed": cfg["seed"],
            "config": cfg,
            "nominal_timesteps": cfg["total_timesteps"],
            "device": "cpu",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "git_commit": git_sha,
            "source_sha256": source_hashes,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "versions": {
                p: importlib.metadata.version(p)
                for p in (
                    "stable-baselines3",
                    "torch",
                    "gymnasium",
                    "numpy",
                    "tensorboard",
                )
            },
            "selection": "final checkpoint (no selection using final evaluation seeds)",
        }
        write_json(run_dir / "metadata.json", {**metadata, "status": "running"})
        model = ALGOS[algo](
            cfg["policy"],
            env,
            seed=cfg["seed"],
            device="cpu",
            verbose=0,
            tensorboard_log=str(run_dir / "tb"),
            **cfg["hyperparams"],
        )
        started = time.perf_counter()
        model.learn(total_timesteps=cfg["total_timesteps"], tb_log_name="train", callback=callback, log_interval=1)
        seconds = time.perf_counter() - started
        model.save(model_dir / "final.zip")
        metadata.update(
            status="complete",
            actual_timesteps=model.num_timesteps,
            training_seconds=seconds,
            validation_final_mean=callback.history[-1]["mean_reward"],
            validation_best_mean=callback.best_mean,
            best_validation_timesteps=min(
                row["timesteps"] for row in callback.history if row["mean_reward"] == callback.best_mean
            ),
        )
    except BaseException as exc:
        write_json(
            run_dir / "metadata.json",
            {**locals().get("metadata", {}), "status": "failed", "error": f"{type(exc).__name__}: {exc}"},
        )
        raise
    finally:
        env.close()
        callback.env.close()
        if "model" in locals() and hasattr(model, "_logger"):
            model.logger.close()
    # Monitor сброшен и закрыт; сохраняем компактный CSV с фактическим шагом конца эпизода.
    rows, steps = [], 0
    with (run_dir / "episodes.monitor.csv").open(encoding="utf-8") as file:
        next(file)
        for row in csv.DictReader(file):
            steps += int(row["l"])
            rows.append({"timesteps": steps, "reward": float(row["r"]), "length": int(row["l"])})
    with (run_dir / "rewards.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["timesteps", "reward", "length"])
        writer.writeheader()
        writer.writerows(rows)
    write_json(run_dir / "metadata.json", metadata)
    write_json(model_dir / "final.json", metadata)
    shutil.copyfile(model_dir / "final.zip", models_dir / f"{algo}.zip")
    write_json(models_dir / f"{algo}.json", metadata)
    compact_dir.mkdir(parents=True, exist_ok=False)
    for name in ("config.yaml", "metadata.json", "validation.json", "rewards.csv"):
        shutil.copyfile(run_dir / name, compact_dir / name)
    write_json(results_dir / f"selected_{algo}.json", {"algo": algo, "run_id": run_id})
    print(json.dumps(metadata, indent=2, ensure_ascii=False), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-id", help="Уникальное имя; существующие запуски не перезаписываются.")
    args = parser.parse_args()
    try:
        train(load_cfg(args.config), args.run_id)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
