import pygame
import pytest

from lab06.demo import demo
from lab06.record import record


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_video_complete_and_readable(trained, tmp_path, algo):
    root, _ = trained
    output = tmp_path / algo
    result = record(algo, episodes=1, model_path=root / "models" / f"{algo}.zip", output=output)
    assert result["episodes"] == 1
    assert result["decoded_frames"][0] == result["lengths"][0] + 1
    assert (output / "manifest.json").is_file()
    with pytest.raises(FileExistsError):
        record(algo, episodes=1, model_path=root / "models" / f"{algo}.zip", output=output)


@pytest.mark.parametrize("algo", ["ppo", "dqn", "random"])
def test_demo_headless_smoke(trained, tmp_path, monkeypatch, algo):
    root, _ = trained
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    model_path = None if algo == "random" else root / "models" / f"{algo}.zip"
    screenshot = tmp_path / f"{algo}.png"
    result = demo(algo, model_path, episodes=1, fps=0, screenshot=screenshot)
    assert result["completed_episodes"] == 1
    assert screenshot.is_file()


def test_invalid_demo():
    with pytest.raises(ValueError):
        demo("unknown")


@pytest.mark.parametrize("close_type", [pygame.QUIT, pygame.KEYDOWN])
def test_demo_keyboard_and_close(monkeypatch, close_type):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    close_event = pygame.event.Event(close_type, key=pygame.K_ESCAPE)
    events = iter(
        [
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)],
            [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_r)],
            [close_event],
        ]
    )
    monkeypatch.setattr(pygame.event, "get", lambda: next(events))
    result = demo("random", fps=0)
    assert result["completed_episodes"] == 0
    assert not pygame.display.get_init()
