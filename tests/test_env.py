import numpy as np
import pytest

from lab06.common import make_env


def test_standard_spaces_and_seed():
    env = make_env()
    try:
        assert env.observation_space.shape == (4,)
        assert env.observation_space.dtype == np.float32
        assert env.action_space.n == 2
        assert env.spec.max_episode_steps == 500
        first, _ = env.reset(seed=42)
        again, _ = env.reset(seed=42)
        np.testing.assert_array_equal(first, again)
        obs, reward, terminated, truncated, _ = env.step(0)
        assert env.observation_space.contains(obs)
        assert reward == 1
        assert type(terminated) is bool
        assert type(truncated) is bool
    finally:
        env.close()


def test_failure_gives_standard_reward_and_termination():
    env = make_env()
    try:
        env.reset(seed=42)
        # Управляемое начальное состояние исключительно в тесте границы завершения.
        env.unwrapped.state = np.array([0.0, 0.0, 0.3, 0.0])
        _, reward, terminated, truncated, _ = env.step(1)
        assert terminated and not truncated
        assert reward == 1
    finally:
        env.close()


def test_time_limit_is_500():
    env = make_env()
    try:
        env.reset(seed=42)
        for step in range(500):
            env.unwrapped.state = np.zeros(4)
            _, reward, terminated, truncated, _ = env.step(step % 2)
            assert reward == 1 and not terminated
            assert truncated == (step == 499)
    finally:
        env.close()


@pytest.mark.parametrize("mode", [None, "rgb_array"])
def test_supported_render_modes(mode):
    env = make_env(mode)
    try:
        env.reset(seed=0)
        if mode:
            assert env.render().shape == (400, 600, 3)
    finally:
        env.close()
