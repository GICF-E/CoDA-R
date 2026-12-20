"""Regression tests on the actual training, statistics and scheduling paths."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from experiment.common.io_util import append_jsonl, load_json, load_jsonl, write_json
from experiment.common.runner import CellSpec, RunOptions, prepare_output, run_cells
from experiment.experiments import ablations, diagnostics as tail_study, main, mechanisms, pilot, scale, tuning
from experiment.experiments.mechanisms import vuln_metrics
from experiment.experiments.methods import C_SCALE, build_config, grid
from experiment.experiments.protocol import ABLATION_GAMES, DEV_SEEDS, MAIN_BUDGET, MAIN_SEEDS, TUNE_SEEDS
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
    assert cfg.snapshots_keep == 0 and cfg.oracle == "ppo"
    assert (pool.sampling.detection, pool.sampling.probe_games, pool.estimator.kappa) == ("probe", 64, 16)
    for variants in (pilot.POOL, ablations.VARIANTS):
        assert sorted(v["probe_games"] for v in variants.values() if set(v) == {"probe_games"}) == [16, 32]
    for smoke, expected in [(False, (16, 32, 64)), (True, (2, 4, 8))]:
        _, cells = pilot.specs(smoke)
        by_arm = {c.payload["variant"]: c.payload["config"] for c in cells if c.payload["phase"] == 3}
        assert "probes 64" not in by_arm
        assert by_arm["full"]["snapshots_keep"] == by_arm["probes 16"]["snapshots_keep"] == 2
        assert by_arm["no snapshots"]["snapshots_keep"] == 0
        for name, budget in zip(("probes 16", "probes 32", "full"), expected):
            assert by_arm[name]["probe_games"] == budget and by_arm[name]["kappa"] == 16
        assert by_arm[pilot.COMBINED] == {**by_arm["probes 16"], "snapshots_keep": 0,
                                          "label": f"P3 {pilot.COMBINED}"}


def test_formal_pool_settings_and_matched_controls(tmp_path: Path):
    # Build real-budget grids from deterministic stand-in selections, without running any tuning.
    for stage, methods in tuning.STAGES.items():
        path = tuning.selected_path(tmp_path, stage)
        path.parent.mkdir()
        selected = {env: {method: grid(method, env)[0] for method in methods} for env in tuning.MAIN_GAMES}
        write_json(path, dict(smoke = False, selected = selected))
    grids = [tuning._stage1_specs("b", {env: 0.1 for env in tuning.MAIN_GAMES}, False),
             main.specs(tmp_path, False), scale._train_specs(tmp_path, False),
             tail_study.specs(tmp_path, False), mechanisms._retention_specs(tmp_path, False)[1]]
    for specs in grids:
        configs = [s.payload["config"] for s in specs]
        assert any(c["rule"] == "coda_r" for c in configs)
        for c in configs:
            if c["rule"] == "coda_r":
                assert (c["snapshots_keep"], c["detection"], c["probe_games"], c["kappa"]) == (0, "probe", 64, 16)
            elif c["rule"] in ("pfsp", "uniform"):
                assert c["snapshots_keep"] == 2
    for builder in (mechanisms._vuln_specs, mechanisms._open_specs, mechanisms._hole_specs):
        _, branches = builder(tmp_path, False)
        assert all(s.payload["config"]["snapshots_keep"] == 0 for s in branches)
    by_label = {s.payload["ablation"]: s.payload["config"] for s in ablations.specs(tmp_path, False)}
    base = by_label[ablations.BASE_LABEL]
    assert base["snapshots_keep"] == 0
    assert "A9 snapshots kept 0" not in by_label
    for n in (2, 4):
        label = f"A9 snapshots kept {n}"
        assert by_label[label] == dict(base, label = label, snapshots_keep = n)
    assert by_label["A11 matched PFSP"] == dict(base, label = "A11 matched PFSP", rule = "pfsp")


def test_pilot_extension_only_runs_the_missing_corner(tmp_path: Path):
    bases, cells = pilot.specs(False)
    old = [s for s in bases + cells if s.payload.get("variant") != pilot.COMBINED]
    assert len(old) == 246
    # Existing v2 paths, including the reference to the distilled P1 starting weights.
    assert {"goofspiel4_pilot-base_s910_ab484956", "goofspiel4_P1-full_s910_1f60c060",
            "goofspiel4_P3-full_s910_2bbf5ec7"} <= {s.cell_id for s in old}
    write_json(tmp_path / "protocol.json", dict(protocol = "old", smoke = False))
    for spec in old:
        append_jsonl(tmp_path / "cells.jsonl", dict(cell_id = spec.cell_id, status = "done"))
    calls = []

    def record(payload, _path):
        cfg = payload["config"]
        calls.append((payload["phase"], cfg["env"], cfg["seed"], cfg["snapshots_keep"], cfg["probe_games"], cfg["kappa"]))
        return {}

    options = RunOptions(tmp_path, resume = True)
    for _ in range(2):
        prepare_output(options)
        records = run_cells(bases + cells, record, options)
        assert len(records) == 252 and all(r["status"] == "done" for r in records.values())
    assert calls == [(3, env, seed, 0, 16, 16) for env in ABLATION_GAMES for seed in DEV_SEEDS]


def test_pilot_rebuilds_tables_without_plotting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from experiment.experiments import report

    plots = []
    monkeypatch.setattr(report, "plot_curves", lambda out, groups, key, *args, **kwargs: plots.append(key))
    spec = next(s for s in pilot.specs(False)[1] if s.payload["variant"] == "selfplay")
    cell = tmp_path / spec.cell_id
    cell.mkdir()
    append_jsonl(tmp_path / "cells.jsonl", dict(cell_id = spec.cell_id, payload = spec.payload, status = "done"))
    for games in (0, spec.payload["config"]["budget"]):
        append_jsonl(cell / "rollouts.jsonl", dict(games = games, exploitability = 0.25))

    pilot.run_pilot(RunOptions(tmp_path, resume = True, max_cells = 0))
    table = load_json(tmp_path / "records.json")["table"]
    assert table[0]["tail_mean"]["values"] == [0.25]
    assert table[0]["diagnostics"]["pool_mass"] is None
    assert (tmp_path / "summary.md").exists() and not plots
    report.write_grid_report(tmp_path, "formal", [], [], 0)
    assert plots == ["exploitability", "entropy"]


def test_snapshot_probe_report_pairs_only_complete_seeds():
    runs = []
    for name, value, probes in zip(("full", "no snapshots", "probes 16", pilot.COMBINED),
                                   (0.5, 0.4, 0.4, 0.2), (64, 32, 16, 8)):
        cfg = build_config("coda_r", "leduc_poker", 910, 512, {}, label = f"P3 {name}", **pilot.POOL[name])
        history = [dict(games = g, exploitability = value) for g in (0, 512)]
        summary = dict(breakdown = dict(probe = probes), learner_games = 512 - probes)
        runs.append(CellResult(name, cfg, {}, summary, history, []))
    runs.append(replace(runs[-1], cfg = replace(runs[-1].cfg, seed = 911)))
    rows = [line for line in pilot._snapshot_probe_lines(runs) if line.startswith("|leduc_poker|")]
    assert rows == ["|leduc_poker|910|0.5|0.4|0.4|0.2|-0.1|32 / 8|32 / 8|"]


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
    hooks = TrainHooks(initial_members = [(f"ext_{i}", UniformActor()) for i in range(8)])
    result = run_training(cfg, tmp_path, hooks)
    assert result["breakdown"] == {"probe": 64, "learner": 448}
    assert result["games"] == 512 and result["learner_games"] == 448
    assert calls[0] == (False, [0, 1] * 32) and len(calls) == 2
    assert calls[1][0] and len(calls[1][1]) == 448
    row = load_jsonl(tmp_path / "rollouts.jsonl")[-1]
    assert list(row["probes_by_id"].values()) == [8] * 8
    assert row["no_gradient_share"] == pytest.approx(0.125)


def test_resume_ignores_source_version_but_distinguishes_configs(tmp_path: Path):
    manifest, ledger = tmp_path / "protocol.json", tmp_path / "cells.jsonl"
    write_json(manifest, dict(protocol = "unrelated-source-version", smoke = False))
    old = CellSpec("same", dict(probe_games = 32))
    new = CellSpec("same", dict(probe_games = 64))
    assert old.cell_id != new.cell_id
    append_jsonl(ledger, dict(status = "done", cell_id = old.cell_id))
    before = ledger.read_bytes()
    prepare_output(RunOptions(tmp_path, resume = True))
    assert ledger.read_bytes() == before
    assert load_json(manifest) == {"smoke": False}


def test_tuning_selection_ignores_source_version_but_checks_smoke(tmp_path: Path):
    path = tmp_path / "selected.json"
    selected = {"leduc_poker": {"rnad": {"eta": 0.1}}}
    for meta in ({"protocol": "legacy"}, {}):
        write_json(path, dict(selected = selected, smoke = False, **meta))
        assert tuning._selected(path, False) == selected
        with pytest.raises(ValueError, match = "smoke"):
            tuning._selected(path, True)


def test_resume_checks_smoke(tmp_path: Path):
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


def test_shaping_reuses_frozen_anchor_and_preserves_rewards():
    game = load_game("kuhn_poker")
    torch.manual_seed(48)
    learner = PPOLearner(SmallMLP(*obs_and_action_size(game), 8), PPOHyper(epochs = 1), "cpu")
    learner.snapshot_anchor()
    assert learner.anchor is not None
    with torch.no_grad():
        learner.net.pi.bias[0] += 0.4
    steps, _ = play_batch(game, learner, [Match(None, i % 2, mirror = True) for i in range(8)],
                          np.random.default_rng(3), make_scorer(game), both_seats = True, shaping = True)
    expected = [s.reward + 0.25 * (s.opponent_log_ratio - s.logp + learner.anchor_logp(s.obs, s.mask, s.action))
                for s in steps]
    calls = []
    handle = learner.anchor.register_forward_hook(lambda *_: calls.append(1))
    learner.update(steps, field_mass = 1.2, shaping_eta = 0.3)
    handle.remove()
    assert len(calls) == 1
    np.testing.assert_allclose([s.reward for s in steps], expected, atol = 1e-6)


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
                    games_per_rollout = 50, probe_games = 8, hidden = 8, epochs = 1, snapshots_keep = 1)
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
