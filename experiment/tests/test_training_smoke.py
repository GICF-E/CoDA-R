from pathlib import Path

import numpy as np
import torch

from experiment.common.io_util import load_jsonl
from experiment.experiments.methods import build_config
from experiment.neural.budget import measured_run
from experiment.neural.config import RunConfig
from experiment.neural.nfsp import run_nfsp
from experiment.neural.psro import run_psro
from experiment.neural.train import TrainHooks, TrainingRun, run_training


def _evals(cell: Path) -> list[dict]:
    return [h for h in load_jsonl(cell / "rollouts.jsonl") if h.get("evaluation")]


def test_coda_r_run_stops_exactly_at_budget_and_inserts_oracles(tmp_path: Path):
    cfg = build_config("coda_r", "kuhn_poker", 0, 4_000_000, dict(ent_final = 0.01, eta = 0.1)).shrunk()
    summary = run_training(cfg, tmp_path)
    assert summary["games"] == cfg.budget
    assert summary["n_oracles"] >= 1
    history = load_jsonl(tmp_path / "rollouts.jsonl")[1:]
    assert history[0]["probe_games"] == 0
    assert any(row["probe_games"] == cfg.probe_games for row in history)
    assert all(m.startswith("oracle_") for row in history for m in row.get("pool_ids", []))
    evals = _evals(tmp_path)
    assert evals[0]["games"] == 0 and evals[-1]["games"] == cfg.budget
    assert all(np.isfinite(h["exploitability"]) for h in evals)
    assert any("mix_average_expl" in h for h in load_jsonl(tmp_path / "rollouts.jsonl"))
    assert (tmp_path / "oracles.jsonl").is_file()


def test_no_oracle_control_uses_whole_budget_for_self_play(tmp_path: Path):
    cfg = build_config("coda_r_no_oracle", "kuhn_poker", 0, 4_000_000, {}).shrunk()
    summary = run_training(cfg, tmp_path)
    assert summary["breakdown"] == {"learner": cfg.budget}
    assert all(not row.get("pool_ids") for row in load_jsonl(tmp_path / "rollouts.jsonl"))


def test_exact_estimator_and_post_paths(tmp_path: Path):
    for i, extra in enumerate((dict(loss_estimator = "exact"), dict(detection = "post"), dict(rule = "pfsp"))):
        cfg = build_config("coda_r", "kuhn_poker", 0, 4_000_000, dict(ent_final = 0.01, eta = 0.1), **extra).shrunk()
        assert run_training(cfg, tmp_path / str(i))["games"] == cfg.budget


@measured_run
def test_outer_mirror_is_frozen_from_the_first_rollout(tmp_path: Path):
    cfg = RunConfig(env = "kuhn_poker", label = "A6", seed = 100, budget = 128,
                    mirror_refresh = "outer", outer_rollouts = 2, games_per_rollout = 16)
    run = TrainingRun(cfg, tmp_path, TrainHooks())
    first = run.mirror_snapshot
    assert first is not None
    initial = run.learner.net.pi.weight.detach().clone()
    with torch.no_grad():
        run.learner.net.pi.weight.add_(1.0)
    assert torch.equal(first.net.pi.weight, initial)
    run._outer_boundary(roll = 1, latest_table = None)
    assert run.mirror_snapshot is not None
    assert torch.equal(run.mirror_snapshot.net.pi.weight, run.learner.net.pi.weight)


def test_nfsp_repeats_with_the_same_chance_seed(tmp_path: Path):
    cfg = RunConfig(env = "kuhn_poker", label = "nfsp", seed = 100, budget = 128,
                    algorithm = "nfsp", hidden = 8, games_per_rollout = 32, eval_points = 3,
                    nfsp_anticipatory = 0.5, nfsp_min_buffer = 8, nfsp_batch_size = 8,
                    nfsp_learn_every = 4, nfsp_reservoir_capacity = 256, nfsp_replay_capacity = 256)
    curves = []
    for name in ("first", "repeat"):
        run_nfsp(cfg, tmp_path / name)
        curves.append([(r["games"], r["exploitability"]) for r in _evals(tmp_path / name)])
    assert curves[0][-1][0] == cfg.budget
    assert curves[0] == curves[1]


def test_psro_spends_the_whole_budget(tmp_path: Path):
    cfg = RunConfig(env = "kuhn_poker", label = "psro", seed = 0, budget = 4_000_000, algorithm = "psro", oracle = "ppo").shrunk()
    summary = run_psro(cfg, tmp_path)
    assert summary["games"] == cfg.budget and summary["n_members"] >= 2
