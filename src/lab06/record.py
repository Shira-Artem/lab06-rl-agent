"""Запись пяти полных эпизодов с проверкой декодирования всех MP4."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import imageio.v2 as imageio
import numpy as np
from gymnasium.wrappers import RecordVideo

from .common import ALGOS, RESULTS, load_model, make_env, resolve_model, write_json
from .rendering import HUD


def record(
    algo: str, episodes: int = 5, model_path: Path | None = None, output: Path | None = None, seed: int = 800_000
) -> dict:
    if episodes <= 0:
        raise ValueError("Число эпизодов должно быть положительным.")
    path = resolve_model(algo, model_path)
    model = load_model(algo, path)
    output = output or RESULTS / "videos" / algo / (f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Каталог записи не пуст: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    env = RecordVideo(
        HUD(make_env("rgb_array"), algo),
        video_folder=str(output),
        episode_trigger=lambda episode: True,
        name_prefix=algo,
        disable_logger=True,
    )
    rewards, lengths = [], []
    try:
        for episode in range(episodes):
            obs, _ = env.reset(seed=seed + episode)
            total, length = 0.0, 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(int(np.asarray(action).item()))
                total += float(reward)
                length += 1
                if terminated or truncated:
                    break
            rewards.append(total)
            lengths.append(length)
    finally:
        env.close()  # Записывает последний эпизод, даже если ниже проверка завершится ошибкой.
    videos = sorted(output.glob("*.mp4"))
    if len(videos) != episodes:
        raise RuntimeError(f"Ожидалось {episodes} видео, получено {len(videos)}.")
    frames = []
    for index, video in enumerate(videos):
        reader = imageio.get_reader(video)
        try:
            count = sum(1 for _ in reader)
        finally:
            reader.close()
        if count != lengths[index] + 1:
            raise RuntimeError(f"Неполная запись: {video}, кадров {count}, нужно {lengths[index] + 1}.")
        frames.append(count)
    summary = {
        "algo": algo,
        "model": str(path),
        "episodes": episodes,
        "seeds": list(range(seed, seed + episodes)),
        "rewards": rewards,
        "lengths": lengths,
        "videos": [p.name for p in videos],
        "decoded_frames": frames,
        "fps": 50,
    }
    write_json(output / "manifest.json", summary)
    if output.is_relative_to(RESULTS):
        write_json(RESULTS / f"videos_{algo}.json", {**summary, "directory": output.relative_to(RESULTS).as_posix()})
    print(f"Записано и проверено {len(videos)} видео: {output}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=ALGOS, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        record(args.algo, args.episodes, args.model, args.output)
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
