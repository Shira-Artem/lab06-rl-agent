"""Окно CartPole: PPO, DQN или случайный агент. Space/R/Esc — управление."""

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pygame

from .common import ALGOS, load_model, make_env
from .rendering import hud_frame


def demo(
    algo: str,
    model_path: Path | None = None,
    episodes: int = 0,
    seed: int = 700_000,
    fps: int = 50,
    screenshot: Path | None = None,
) -> dict:
    if algo not in {*ALGOS, "random"} or episodes < 0 or fps < 0:
        raise ValueError("Неверные параметры демонстрации.")
    model = None if algo == "random" else load_model(algo, model_path)
    env = make_env("rgb_array")
    completed, rewards, screen = 0, [], None
    pygame.display.init()
    pygame.font.init()
    clock = pygame.time.Clock()
    running, paused, captured = True, False, False
    try:
        while running and (episodes == 0 or completed < episodes):
            episode = completed + 1
            env.action_space.seed(seed + completed)
            obs, _ = env.reset(seed=seed + completed)
            total, restart = 0.0, False
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        running = False
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                        restart = True
                if not running or restart:
                    break
                terminated = truncated = False
                if not paused:
                    action = (
                        env.action_space.sample()
                        if model is None
                        else int(np.asarray(model.predict(obs, deterministic=True)[0]).item())
                    )
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += float(reward)
                frame = hud_frame(env.render(), algo, episode, total, paused)
                if screen is None:
                    screen = pygame.display.set_mode((frame.shape[1], frame.shape[0]))
                pygame.display.set_caption(f"CartPole-v1 | {algo.upper()} | Episode {episode} | Reward {total:.0f}")
                pygame.surfarray.blit_array(screen, np.transpose(frame, (1, 0, 2)))
                pygame.display.flip()
                if screenshot is not None and not captured and (total >= 10 or terminated or truncated):
                    screenshot.parent.mkdir(parents=True, exist_ok=True)
                    imageio.imwrite(screenshot, np.transpose(pygame.surfarray.array3d(screen), (1, 0, 2)))
                    captured = True
                clock.tick(fps if not paused else 20)
                if terminated or truncated:
                    completed += 1
                    rewards.append(total)
                    print(f"{algo.upper()}: episode={episode}, reward={total:.0f}", flush=True)
                    break
    finally:
        env.close()
        pygame.display.quit()
        pygame.font.quit()
    return {"algo": algo, "completed_episodes": completed, "rewards": rewards}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=[*ALGOS, "random"], required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--episodes", type=int, default=0, help="0 — до закрытия окна.")
    parser.add_argument("--seed", type=int, default=700_000)
    parser.add_argument("--fps", type=int, default=50, help="0 — без ограничения скорости.")
    parser.add_argument("--screenshot", type=Path, help="Сохранить реальный кадр окна после первых 10 шагов.")
    args = parser.parse_args()
    try:
        demo(args.algo, args.model, args.episodes, args.seed, args.fps, args.screenshot)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
