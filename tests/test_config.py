from copy import deepcopy

import pytest

from lab06.common import ROOT, load_cfg, validate_cfg


@pytest.mark.parametrize(
    "relative", [path.relative_to(ROOT / "configs").as_posix() for path in sorted((ROOT / "configs").rglob("*.yaml"))]
)
def test_load_project_configs(relative):
    cfg = load_cfg(ROOT / "configs" / relative)
    assert cfg["env"] == "CartPole-v1"
    assert 0 <= cfg["seed"] < 2**32


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("algo", "unknown"),
        ("algo", []),
        ("env", "LunarLander-v3"),
        ("policy", "CnnPolicy"),
        ("total_timesteps", -1),
        ("total_timesteps", True),
        ("seed", -1),
        ("seed", 2**32),
        ("eval_freq", 0),
        ("torch_threads", 0),
        ("hyperparams", []),
        ("eval_seeds", []),
        ("eval_seeds", [42]),
        ("eval_seeds", [900000]),
        ("eval_seeds", [1, 1]),
        ("eval_seeds", [None]),
        ("unknown_field", 1),
    ],
)
def test_invalid_config(key, value):
    cfg = deepcopy(load_cfg(ROOT / "configs/ppo.yaml"))
    cfg[key] = value
    with pytest.raises(ValueError):
        validate_cfg(cfg)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("learning_rate", -0.1),
        ("learning_rate", "bad"),
        ("learning_rate", True),
        ("gamma", 1.1),
        ("n_steps", 3),
        ("batch_size", 1),
        ("n_epochs", 0),
        ("seed", 2),
        ("learning_rate", float("nan")),
        ("unknown", 1),
    ],
)
def test_invalid_hyperparameter(key, value):
    cfg = deepcopy(load_cfg(ROOT / "configs/ppo.yaml"))
    cfg["hyperparams"][key] = value
    with pytest.raises(ValueError):
        validate_cfg(cfg)


def test_yaml_errors_and_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cfg(tmp_path / "missing.yaml")
    path = tmp_path / "bad.yaml"
    path.write_text("a: [broken", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML"):
        load_cfg(path)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_cfg(path)


def test_missing_required_fields():
    with pytest.raises(ValueError, match="поля"):
        validate_cfg({"algo": "ppo"})
