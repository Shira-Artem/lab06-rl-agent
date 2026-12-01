"""Общий HUD демонстрации и видеозаписи; не влияет на MDP."""

import os

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import pygame  # noqa: E402


def hud_frame(frame: np.ndarray, algo: str, episode: int, reward: float, paused: bool = False) -> np.ndarray:
    if not pygame.font.get_init():
        pygame.font.init()
    surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
    pygame.draw.rect(surface, "#172338", (0, 0, surface.get_width(), 58))
    font = pygame.font.Font(None, 26)
    small = pygame.font.Font(None, 21)
    label = f"{algo.upper()}   Episode {episode}   Reward {reward:.0f}/500"
    surface.blit(font.render(label, True, "#ffffff"), (14, 8))
    controls = "SPACE: pause   R: restart   ESC: close" + ("   PAUSED" if paused else "")
    surface.blit(small.render(controls, True, "#c8d6ed"), (14, 35))
    return np.transpose(pygame.surfarray.array3d(surface), (1, 0, 2))


class HUD(gym.Wrapper):
    def __init__(self, env, algo: str):
        super().__init__(env)
        self.algo, self.episode, self.reward = algo, 0, 0.0

    def reset(self, **kwargs):
        self.episode += 1
        self.reward = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        transition = self.env.step(action)
        self.reward += float(transition[1])
        return transition

    def render(self):
        return hud_frame(self.env.render(), self.algo, self.episode, self.reward)
