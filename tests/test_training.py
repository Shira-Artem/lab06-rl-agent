import json

import numpy as np
import pytest

from lab06.common import ALGOS, episode_rewards, load_model, make_env, resolve_model
from lab06.train import train


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_real_training_save_load_and_artifacts(trained, algo):
    root, metadata = trained
    meta = metadata[algo]
    assert meta["actual_timesteps"] == 128
    assert meta["training_seconds"] > 0
    assert meta["status"] == "complete"
    model_path = root / "models" / algo / "smoke" / "final.zip"
    model = load_model(algo, model_path)
    alias = load_model(algo, root / "models" / f"{algo}.zip")
    assert model.num_timesteps == 128
    env = make_env()
    try:
        obs, _ = env.reset(seed=7)
        np.testing.assert_array_equal(
            model.predict(obs, deterministic=True)[0], alias.predict(obs, deterministic=True)[0]
        )
    finally:
        env.close()
    run = root / "runs" / algo / "smoke"
    assert list((run / "tb").rglob("events.out.tfevents.*"))
    assert (run / "rewards.csv").stat().st_size > 30
    validation = json.loads((run / "validation.json").read_text())
    assert [r["timesteps"] for r in validation["evaluations"]] == [0, 64, 128]
    assert validation["evaluations"][-1]["rewards"] == episode_rewards(model, [10000])
    assert (root / "results/experiments" / algo / "smoke/config.yaml").is_file()
    assert model_path.with_suffix(".json").is_file()


def test_repeated_run_refused(trained):
    root, metadata = trained
    with pytest.raises(FileExistsError):
        train(metadata["ppo"]["config"], "smoke", runs_dir=root / "runs", models_dir=root / "models")


def test_compact_result_collision_refused_before_training(trained, tmp_path):
    _, metadata = trained
    (tmp_path / "results/experiments/ppo/existing").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        train(
            metadata["ppo"]["config"],
            "existing",
            runs_dir=tmp_path / "runs",
            models_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
        )
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("run_id", ["../outside", "a/b", "bad.id", "space name"])
def test_invalid_run_id(trained, run_id):
    _, metadata = trained
    with pytest.raises(ValueError):
        train(metadata["ppo"]["config"], run_id=run_id)


@pytest.mark.parametrize("algo", ["ppo", "dqn"])
def test_evaluation_is_deterministic_without_learning(trained, algo):
    root, _ = trained
    model = load_model(algo, root / "models" / f"{algo}.zip")
    before = model.num_timesteps
    first = episode_rewards(model, [60000, 60001])
    assert first == episode_rewards(model, [60000, 60001])
    assert len(first) == 2
    assert all(1 <= r <= 500 for r in first)
    assert model.num_timesteps == before


def test_missing_model_and_unknown_algo(tmp_path):
    with pytest.raises(FileNotFoundError, match="Release"):
        load_model("ppo", tmp_path / "absent.zip")
    with pytest.raises(ValueError):
        resolve_model("unknown")
    with pytest.raises(ValueError):
        episode_rewards(ALGOS["ppo"], [])


def test_training_failure_is_recorded(trained, tmp_path, monkeypatch):
    _, metadata = trained

    class FailedPPO(ALGOS["ppo"]):
        def learn(self, *args, **kwargs):
            raise RuntimeError("Injected training failure")

    monkeypatch.setitem(ALGOS, "ppo", FailedPPO)
    with pytest.raises(RuntimeError, match="Injected"):
        train(
            metadata["ppo"]["config"],
            "failed",
            runs_dir=tmp_path / "runs",
            models_dir=tmp_path / "models",
            results_dir=tmp_path / "results",
        )
    data = json.loads((tmp_path / "runs/ppo/failed/metadata.json").read_text())
    assert data["status"] == "failed"
    assert "Injected" in data["error"]
