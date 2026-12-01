import json

import pytest

from lab06.evaluate import comparison_table, compute_metrics, evaluate


def test_known_metrics_and_threshold():
    data = compute_metrics([400, 450, 500])
    assert data["mean_reward"] == 450
    assert data["std_reward"] == pytest.approx((5000 / 3) ** 0.5)
    assert data["min_reward"] == 400
    assert data["max_reward"] == 500
    assert data["max_reward_episodes"] == 1
    assert data["threshold_reached"]
    assert data["episode_rewards"] == [400, 450, 500]
    assert not compute_metrics([449])["threshold_reached"]


@pytest.mark.parametrize("rewards", [[], [float("nan")], [float("inf")], [[1, 2]]])
def test_invalid_rewards(rewards):
    with pytest.raises(ValueError):
        compute_metrics(rewards)


def test_evaluation_files_and_comparison(trained, tmp_path):
    root, _ = trained
    for algo in ("ppo", "dqn"):
        result = evaluate(
            algo, root / "models" / f"{algo}.zip", seeds=[60000, 60001], output=tmp_path / f"eval_{algo}.json"
        )
        assert result["episodes"] == 2
        assert len(result["model_sha256"]) == 64
        assert result["actual_timesteps"] == 128
        assert result["training_seed"] == 42
        assert json.loads((tmp_path / f"eval_{algo}.json").read_text()) == result
    assert len(comparison_table(tmp_path)) == 2
    assert len((tmp_path / "comparison.csv").read_text().splitlines()) == 3


def test_no_comparison_files(tmp_path):
    assert comparison_table(tmp_path) == []
