"""Общие пути, проверка конфигураций и стандартная среда CartPole."""

import inspect
import json
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[2]
RUNS, MODELS, RESULTS = ROOT / "runs", ROOT / "models", ROOT / "results"
ALGOS = {"ppo": PPO, "dqn": DQN}
FINAL_SEEDS = tuple(range(900_000, 900_020))
VALIDATION_SEEDS = tuple(range(10_000, 10_010))


def write_json(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def validate_cfg(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("Конфигурация должна быть YAML-словарём.")
    required = {"algo", "env", "policy", "seed", "total_timesteps", "hyperparams"}
    if missing := required - cfg.keys():
        raise ValueError(f"Отсутствуют поля: {sorted(missing)}")
    allowed = required | {"eval_freq", "eval_seeds", "torch_threads", "experiment"}
    if unknown := cfg.keys() - allowed:
        raise ValueError(f"Неизвестные поля: {sorted(unknown)}")
    if (
        not isinstance(cfg["algo"], str)
        or cfg["algo"] not in ALGOS
        or cfg["env"] != "CartPole-v1"
        or cfg["policy"] != "MlpPolicy"
    ):
        raise ValueError("Поддерживаются ppo/dqn, CartPole-v1 и MlpPolicy.")
    for key in ("seed", "total_timesteps", "eval_freq", "torch_threads"):
        value = cfg.get(key, {"eval_freq": 10000, "torch_threads": 1}.get(key))
        minimum = 0 if key == "seed" else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key}: требуется целое число >= {minimum}.")
    if cfg["seed"] >= 2**32:
        raise ValueError("seed должен быть меньше 2**32.")
    seeds = cfg.get("eval_seeds", list(VALIDATION_SEEDS))
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
        or set(seeds) & (set(FINAL_SEEDS) | {cfg["seed"]})
    ):
        raise ValueError("eval_seeds: уникальные seed, отличные от обучающего и итоговых.")
    hp = cfg["hyperparams"]
    if not isinstance(hp, dict):
        raise ValueError("hyperparams должен быть словарём.")
    controlled = {"policy", "env", "seed", "device", "verbose", "tensorboard_log"}
    allowed_hp = set(inspect.signature(ALGOS[cfg["algo"]].__init__).parameters) - controlled - {"self"}
    if unknown := hp.keys() - allowed_hp:
        raise ValueError(f"Неизвестные гиперпараметры: {sorted(unknown)}")
    for key, value in hp.items():
        if isinstance(value, (int, float)) and not math.isfinite(value):
            raise ValueError(f"{key}: требуется конечное число.")
    for key in ("learning_rate", "max_grad_norm"):
        if key in hp and (type(hp[key]) not in (int, float) or hp[key] <= 0):
            raise ValueError(f"{key} должен быть положительным числом.")
    for key in (
        "gamma",
        "gae_lambda",
        "tau",
        "exploration_fraction",
        "exploration_initial_eps",
        "exploration_final_eps",
        "clip_range",
    ):
        if key in hp and (type(hp[key]) not in (int, float) or not 0 <= hp[key] <= 1):
            raise ValueError(f"{key} должен находиться в [0, 1].")
    for key in ("batch_size", "n_steps", "n_epochs", "buffer_size", "train_freq", "target_update_interval"):
        if key in hp and (type(hp[key]) is not int or hp[key] <= 0):
            raise ValueError(f"{key} должен быть положительным целым.")
    if "learning_starts" in hp and (type(hp["learning_starts"]) is not int or hp["learning_starts"] < 0):
        raise ValueError("learning_starts должен быть неотрицательным целым.")
    if cfg["algo"] == "ppo":
        n_steps, batch = hp.get("n_steps", 2048), hp.get("batch_size", 64)
        if batch <= 1 or n_steps <= 1 or batch > n_steps or n_steps % batch:
            raise ValueError("PPO: n_steps > 1 и кратно batch_size > 1 (одна среда).")
    return cfg


def load_cfg(path: str | Path) -> dict:
    try:
        cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Некорректный YAML: {path}") from exc
    return validate_cfg(cfg)


def make_env(render_mode: str | None = None, monitor_path: Path | None = None):
    """Никаких изменений динамики, наград и лимита времени."""
    env = gym.make("CartPole-v1", render_mode=render_mode)
    return Monitor(env, filename=str(monitor_path) if monitor_path else None)


def resolve_model(algo: str, model_path: str | Path | None = None) -> Path:
    if algo not in ALGOS:
        raise ValueError(f"Неизвестный алгоритм: {algo}")
    path = Path(model_path) if model_path else MODELS / f"{algo}.zip"
    if not path.is_file():
        raise FileNotFoundError(
            f"Модель не найдена: {path}. Обучите агента или распакуйте архив Release в корень проекта."
        )
    return path


def load_model(algo: str, model_path: str | Path | None = None):
    torch.set_num_threads(1)
    return ALGOS[algo].load(resolve_model(algo, model_path), device="cpu")


def episode_rewards(model, seeds, env=None) -> list[float]:
    """Новый reset(seed) перед каждым полным эпизодом, без learn()."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("Нужен хотя бы один оценочный seed.")
    owned = env is None
    env = make_env() if owned else env
    rewards = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=int(seed))
            total = 0.0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
                total += float(reward)
                if terminated or truncated:
                    break
            rewards.append(total)
    finally:
        if owned:
            env.close()
    return rewards
