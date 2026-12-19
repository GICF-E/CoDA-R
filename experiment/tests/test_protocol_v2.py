"""Regression tests on the actual training, statistics and scheduling paths."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from experiment.common.io_util import load_jsonl, write_json
from experiment.common.runner import RunOptions, prepare_output, protocol_id
from experiment.experiments import ablations, pilot
from experiment.experiments.mechanisms import vuln_metrics
from experiment.experiments.methods import C_SCALE, build_config, grid
from experiment.experiments.protocol import DEV_SEEDS, MAIN_BUDGET, MAIN_SEEDS, TUNE_SEEDS
from experiment.experiments.report import CellResult, detection_events, diagnostics
from experiment.experiments.scale import _held_checkpoint
from experiment.neural.budget import measured_run
from experiment.neural.config import RunConfig, config_from_dict
from experiment.neural.envs import load_game, make_scorer, obs_and_action_size, score_span
from experiment.neural.evals import (
    aggregate, exact_loss, exploitability_of_table, fast_aggregate, fast_exploitability, fast_tabular,
    policy_values, tabular_from_callable, to_tabular,
)
from experiment.neural.holes import infoset_profiles, select_holes
from experiment.neural.mlp import SmallMLP
from experiment.neural.play import Match, play_batch
from experiment.neural.policies import UniformActor, frozen_actor
from experiment.neural.ppo import PPOHyper, PPOLearner, gae, weighted_standardize
from experiment.neural.schedule import learning_rate
from experiment.neural.train import TrainHooks, TrainingRun, build_pool, run_training
from experiment.registry import expand


def test_pilot_does_not_need_or_use_selections():
    assert expand("pilot") == ["pilot"] and "pilot" not in expand("formal")
    assert set(DEV_SEEDS).isdisjoint(MAIN_SEEDS + TUNE_SEEDS)
    bases, cells = pilot.specs(False)
    assert len({s.cell_id for s in cells + bases}) == pilot.planned_cells()
    assert {s.payload["phase"] for s in cells} == {1, 2, 3}
    for spec in cells:
        p = spec.payload
        cfg = config_from_dict(p["config"])
        assert cfg.gae_lambda == 0.95
        if p["phase"] == 1:
            assert p["prep"] in {s.cell_id for s in bases}
        else:
            assert p["prep"] is None and cfg.schedule_budget == MAIN_BUDGET
            assert learning_rate(cfg, cfg.budget) == learning_rate(replace(cfg, budget = MAIN_BUDGET), cfg.budget)


def test_probe_budget_is_shared_by_pilot_and_formal_controls():
    cfg = build_config("coda_r", "leduc_poker", 200, MAIN_BUDGET, grid("coda_r", "leduc_poker")[0])
    pool = build_pool(cfg, TrainHooks())
    assert (pool.sampling.detection, pool.sampling.probe_games, pool.estimator.kappa) == ("probe", 64, 16)
    for variants in (pilot.POOL, ablations.VARIANTS):
        assert sorted(v["probe_games"] for v in variants.values() if "probe_games" in v) == [16, 32]
    for smoke, expected in [(False, (16, 32, 64)), (True, (2, 4, 8))]:
        _, cells = pilot.specs(smoke)
        by_arm = {c.payload["variant"]: c.payload["config"] for c in cells if c.payload["phase"] == 3}
        assert "probes 64" not in by_arm
        for name, budget in zip(("probes 16", "probes 32", "full"), expected):
            assert by_arm[name]["probe_games"] == budget and by_arm[name]["kappa"] == 16


def test_full_rollout_spends_64_total_on_paired_probes_before_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from experiment.neural import rollout
    calls = []
    original = rollout.play_batch

    def observe(*args, **kwargs):
        matches = args[2]
        calls.append((kwargs.get("record", True), [m.seat for m in matches]))
        return original(*args, **kwargs)

    monkeypatch.setattr(rollout, "play_batch", observe)
    cfg = build_config("coda_r", "kuhn_poker", 3, 512, {}, evaluate_mixtures = False)
    hooks = TrainHooks(initial_members = [(f"ext_{i}", UniformActor()) for i in range(7)])
    result = run_training(cfg, tmp_path, hooks)
    assert result["breakdown"] == {"probe": 64, "learner": 448}
    assert result["games"] == 512 and result["learner_games"] == 448
    assert calls[0] == (False, [0, 1] * 32) and len(calls) == 2
    assert calls[1][0] and len(calls[1][1]) == 448
    row = load_jsonl(tmp_path / "rollouts.jsonl")[-1]
    assert list(row["probes_by_id"].values()) == [8] * 8
    assert row["no_gradient_share"] == pytest.approx(0.125)


def test_resume_rejects_old_protocol_without_touching_records(tmp_path: Path):
    manifest, ledger = tmp_path / "protocol.json", tmp_path / "cells.jsonl"
    write_json(manifest, dict(protocol = "old-32-game-protocol", smoke = False))
    ledger.write_text('{"status":"done","cell_id":"old"}\n', encoding = "utf-8")
    before = manifest.read_bytes(), ledger.read_bytes()
    with pytest.raises(ValueError, match = "incompatible"):
        prepare_output(RunOptions(tmp_path, resume = True))
    assert (manifest.read_bytes(), ledger.read_bytes()) == before
    write_json(manifest, dict(protocol = protocol_id(), smoke = False))
    prepare_output(RunOptions(tmp_path, resume = True))
    assert ledger.read_bytes() == before[1]


def test_resume_checks_protocol_and_smoke(tmp_path: Path):
    prepare_output(RunOptions(tmp_path))
    (tmp_path / "cells.jsonl").touch()
    with pytest.raises(ValueError, match = "incompatible"):
        prepare_output(RunOptions(tmp_path, smoke = True, resume = True))


def test_batched_gae_respects_unequal_seat_lengths_and_weighted_floor():
    reward = torch.tensor([0., 1., 0.1, 0.6, 0., 0.2])
    value = torch.linspace(0, 0.6, 7)
    done = torch.tensor([False, True, True, False, False, True])
    expected = torch.zeros_like(reward)
    carry = 0.
    for i in reversed(range(len(reward))):
        carry = float(reward[i] - value[i]) + (0 if done[i] else 0.97 * (float(value[i + 1]) + 0.95 * carry))
        expected[i] = carry
    a, ret = gae(reward, value, done, 0.97, 0.95)
    torch.testing.assert_close(a, expected)
    torch.testing.assert_close(ret, expected + value[:-1])
    x = weighted_standardize(torch.tensor([-0.01, 0.01, 9.0]), torch.tensor([0.5, 0.5, 0.]), 0.1)
    torch.testing.assert_close(x, torch.tensor([-0.1, 0.1, 0.]))


def test_mirror_keeps_both_half_weight_trajectories_and_stops_on_kl():
    game = load_game("kuhn_poker")
    torch.manual_seed(7)
    learner = PPOLearner(SmallMLP(*obs_and_action_size(game), 8),
                         PPOHyper(lr = 0.01, batch_size = 8, epochs = 4, target_kl = 1e-10), "cpu")
    steps, _ = play_batch(game, learner, [Match(None, i % 2, mirror = True) for i in range(16)],
                          np.random.default_rng(3), make_scorer(game), both_seats = True)
    terminal = [s.reward for s in steps if s.done]
    assert len(terminal) == 32 and all(s.iw == s.seat_weight == 0.5 for s in steps)
    np.testing.assert_allclose(np.reshape(terminal, (-1, 2)).sum(1), 1)
    metrics = learner.update(steps)
    assert metrics["epochs_done"] == 1
    assert metrics["optimizer_steps"] == np.ceil(len(steps) / 16)


@pytest.mark.parametrize("env", ["kuhn_poker", "goofspiel4", "leduc_poker"])
def test_fast_tree_matches_independent_scalar_reference_and_uniform_scale(env: str):
    game = load_game(env)
    torch.manual_seed(83)
    a, b = [frozen_actor(SmallMLP(*obs_and_action_size(game), 8), "cpu") for _ in range(2)]
    x, y = fast_tabular(game, a), fast_tabular(game, b)
    for table in (x, y, x):
        assert fast_exploitability(game, table) == pytest.approx(exploitability_of_table(game, table), abs = 1e-10)
    weights = np.array([0.25, 0.75])
    mixed = fast_aggregate(game, [x, y], weights)
    reference_mix = aggregate(game, [x, y], weights)
    expected = tabular_from_callable(game, reference_mix.action_probabilities)
    np.testing.assert_allclose(mixed.action_probability_array, expected.action_probability_array, atol = 1e-13)
    assert fast_exploitability(game, mixed) == pytest.approx(exploitability_of_table(game, reference_mix), abs = 1e-10)
    reference = to_tabular(game, a)
    np.testing.assert_allclose(x.action_probability_array, reference.action_probability_array, atol = 2e-7)
    diff = policy_values(game, [x, y])[0] + policy_values(game, [y, x])[1]
    assert exact_loss(game, x, y) == pytest.approx(0.5 - diff / (2 * score_span(game)), abs = 1e-10)

    def second_moment(state):
        if state.is_terminal():
            return state.returns()[0] ** 2
        if state.is_chance_node():
            return sum(p * second_moment(state.child(i)) for i, p in state.chance_outcomes())
        actions = state.legal_actions()
        return sum(second_moment(state.child(i)) for i in actions) / len(actions)
    assert C_SCALE[env] == pytest.approx(score_span(game) / second_moment(game.new_initial_state()) ** 0.5)


def test_probe_truth_is_pre_update_and_reconciles_to_budget(tmp_path: Path):
    cfg = RunConfig("kuhn_poker", "exact", 3, 103, rule = "coda_r", loss_estimator = "exact",
                    games_per_rollout = 50, probe_games = 8, hidden = 8, epochs = 1)
    result = run_training(cfg, tmp_path)
    rows = load_jsonl(tmp_path / "rollouts.jsonl")[1:]
    assert result["breakdown"] == {"probe": 18, "learner": 85}
    assert result["learner_games"] == 85
    assert rows[0]["pool_train_true"] == pytest.approx([0.5])
    for h in rows:
        assert h["pool_train_true"] == h["pool_train_est"]
    assert rows[0]["pool_losses_true"] == rows[1]["pool_train_true"]


@measured_run
def test_snapshot_expiry_frees_slot_before_eviction(tmp_path: Path):
    cfg = RunConfig("kuhn_poker", "cycle", 3, 2048, rule = "coda_r", snapshots_keep = 1, pool_capacity = 2)
    run = TrainingRun(cfg, tmp_path, TrainHooks())
    assert run.pool is not None
    run.pool.add("oracle", None, "oracle")
    run._add_snapshot()
    assert run.pool.ids == ["oracle", "snap_00001"]
    assert load_jsonl(run.events)[-1]["evicted"] == []


def test_checkpoint_does_not_borrow_future_weights():
    assert _held_checkpoint([(4, Path("a")), (9, Path("b"))], 8)[0] == 4


def test_psro_grid_controls_br_entropy_and_learner_entropy_is_separate():
    params = grid("psro", "leduc_poker")
    assert len({p["oracle_ent_final"] for p in params}) == 5
    cfg = build_config("coda_r", "leduc_poker", 2, 128, {"ent_final": 0.2, "coda_c": 3.0})
    assert cfg.oracle_ent_final == 0.01 and cfg.coda_c == pytest.approx(3 * C_SCALE["leduc_poker"])


def test_detection_counts_a_persistent_hole_once_and_retains_censoring():
    cfg = RunConfig("kuhn_poker", "event", 0, 128, rule = "coda_r")
    history = [dict(roll = i, pool_train_ids = ["A"], pool_train_true = [loss], pool_train_field = [weight],
                    pool_ids = ["A"], pool_losses_true = [0.3], pool_field = [0.0], field_mass = 1.)
               for i, (loss, weight) in enumerate([(0.6, 0.), (0.6, 0.1), (0.6, 0.1), (0.4, 0.), (0.6, 0.)])]
    r = CellResult("id", cfg, {}, {"reset_at": None}, history, [])
    assert detection_events(r) == ([1.0], 1)
    assert diagnostics(r)["recall"] == 0.5
    assert vuln_metrics(r)["reset_confirmed"] == 0.
    assert np.isnan(vuln_metrics(r)["t_fix_after_reset"])

def test_merged_goofspiel_paths_do_not_define_an_arbitrary_reach_band():
    game = load_game("goofspiel4")
    uniform = to_tabular(game, UniformActor())
    table = {key: uniform.action_probabilities(uniform.states[i]) for key, i in uniform.state_lookup.items()}
    profiles = infoset_profiles(game, table)
    merged = {k: v for k, v in profiles.items() if not v.unique_own_path}
    assert merged and all(np.isnan(v.own) and np.isfinite(v.on_policy_value) for v in merged.values())
    assert not select_holes(merged, table, ((0., 2.),), 8, 0, 0)[0]


@measured_run
def test_sleeper_reset_needs_uninterrupted_suppression_and_recovery_budget(tmp_path: Path):
    cfg = RunConfig("kuhn_poker", "M1", 0, 80, games_per_rollout = 8, probe_games = 2, hidden = 8,
                    snapshots_keep = 0, exact_loss_every = 1, rule = "coda_r")
    state = SmallMLP(*obs_and_action_size(load_game(cfg.env)), cfg.hidden).state_dict()
    hooks = TrainHooks(initial_members = [("A", UniformActor())], initial_state = state,
                       sleeper_id = "A", suppression = 1, recovery = 3)
    run = TrainingRun(cfg, tmp_path, hooks)
    for roll, loss in enumerate((0.4, 0.4, 0.6, 0.4, 0.4, 0.4, 0.4)):
        run._exact_losses = lambda latest_table, loss = loss: {"A": loss}
        run._rollout(roll)
        assert run.reset_at == (7 if roll == 6 else None)
    run._rollout(7)
    assert run.reset_at == 7
