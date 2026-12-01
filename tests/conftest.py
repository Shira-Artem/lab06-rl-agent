from copy import deepcopy

import pytest

from lab06.common import ROOT, load_cfg
from lab06.train import train


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    metadata = {}
    for algo in ("ppo", "dqn"):
        cfg = deepcopy(load_cfg(ROOT / "configs" / "baseline" / f"{algo}.yaml"))
        cfg.update(total_timesteps=128, eval_freq=64, eval_seeds=[10000])
        if algo == "ppo":
            cfg["hyperparams"].update(n_steps=64, batch_size=32, n_epochs=1)
        else:
            cfg["hyperparams"].update(buffer_size=256, learning_starts=8, batch_size=16, target_update_interval=32)
        metadata[algo] = train(
            cfg, "smoke", runs_dir=root / "runs", models_dir=root / "models", results_dir=root / "results"
        )
    return root, metadata
