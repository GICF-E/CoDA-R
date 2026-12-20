"""Numerical and budget checks for NFSP, PSRO and batched evaluation."""
from pathlib import Path

import numpy as np
import pytest
import torch
from open_spiel.python import rl_environment
from open_spiel.python.pytorch import nfsp as spiel_nfsp

from experiment.common.io_util import load_jsonl
from experiment.experiments.methods import build_config
from experiment.experiments.checks import _board_coherence
from experiment.neural.boards import AbruptBatch
from experiment.neural.budget import current_ledger, measured_run
from experiment.neural.envs import load_game, make_scorer, obs_and_action_size
from experiment.neural.evals import TableCache
from experiment.neural.mlp import SmallMLP
from experiment.neural.nfsp import run_nfsp
from experiment.neural.nfsp_agent import CachedEnvironment, NFSPAgent, _Replay, _Reservoir
from experiment.neural.play import Match, play_batch, play_match
from experiment.neural.policies import MixtureActor, frozen_actor
from experiment.neural.ppo import PPOLearner, PPOHyper, _action_stats
from experiment.neural.psro import run_psro
from experiment.neural.matches import MatrixMatches, play_frozen


def _sample(i: int):
    return spiel_nfsp.Transition(np.array([i]), np.array([i, -i]), np.array([True, False]))


def test_batched_boards_match_openspiel_on_every_move():
    assert _board_coherence()["ok"]


@pytest.mark.parametrize("env", ["liars_dice", "abrupt_dark_hex", "abrupt_phantom_ttt"])
def test_rollout_matches_individual_openspiel_states(env: str, monkeypatch: pytest.MonkeyPatch):
    from experiment.neural import play
    torch.manual_seed(343)
    game = load_game(env)
    dims = obs_and_action_size(game)
    learner = PPOLearner(SmallMLP(*dims, 16), PPOHyper(), "cpu")
    learner.snapshot_anchor()
    foe = frozen_actor(SmallMLP(*dims, 16), "cpu")
    matches = [Match(foe if i % 3 else None, i % 2, mirror = i % 3 == 0) for i in range(128)]

    def rollout():
        torch.manual_seed(312)
        return play_batch(game, learner, matches, np.random.default_rng(42), make_scorer(game),
                          both_seats = True, shaping = True)

    actual, scores = rollout()
    monkeypatch.setattr(AbruptBatch, "for_game", staticmethod(lambda *_: None))
    monkeypatch.setattr(play, "cached_root", lambda *args, **kwargs: None)
    expected, reference = rollout()
    assert scores == reference and len(actual) == len(expected)
    for row, ref in zip(actual, expected):
        for key, val in vars(row).items():
            np.testing.assert_array_equal(val, getattr(ref, key))


def test_ppo_action_statistics_and_gradients_match_categorical():
    torch.manual_seed(77)
    x = torch.randn(128, 5, requires_grad = True)
    logits = x.masked_fill(torch.arange(5) == 4, -1e9)
    actions = torch.randint(4, (128,))
    dist = torch.distributions.Categorical(logits = logits)
    expected = dist.log_prob(actions), dist.entropy()
    actual = _action_stats(logits, actions)
    for y, ref in zip(actual, expected):
        assert torch.equal(y, ref)
    grad = torch.autograd.grad((actual[0] + actual[1]).sum(), x, retain_graph = True)[0]
    reference = torch.autograd.grad((expected[0] + expected[1]).sum(), x)[0]
    assert torch.equal(grad, reference)


def test_buffers_keep_columns_together_and_sample_without_replacement():
    for cls in (_Replay, _Reservoir):
        buf = cls.init(16, _sample(0))
        buf.rng = np.random.default_rng(12)
        for i in range(100):
            buf.append(_sample(i))
        batch = buf.sample(16)
        ids = batch.info_state[:, 0]
        assert len(buf) == len(set(ids)) == 16
        assert np.array_equal(batch.action_probs[:, 0], ids)
        assert np.array_equal(batch.action_probs[:, 1], -ids)
        if cls is _Replay:
            assert set(ids) == set(range(84, 100))
        else:
            assert ids.min() < 84 and ids.max() >= 16
        with pytest.raises(ValueError):
            buf.sample(17)


@pytest.mark.parametrize("env", ["kuhn_poker", "leduc_poker", "goofspiel4", "liars_dice"])
def test_cached_observations_match_spiel_with_chance(env: str):
    game = load_game(env)
    a, b = rl_environment.Environment(game), CachedEnvironment(game)
    a.seed(900)
    b.seed(900)
    rng = np.random.default_rng(912)
    for _ in range(100):
        x, y = a.reset(), b.reset()
        assert x == y
        while not x.last():
            action = int(rng.choice(x.observations["legal_actions"][x.current_player()]))
            x, y = a.step([action]), b.step([action])
            assert x == y


def test_fast_average_matches_torch_and_invalidates_after_update():
    agent = NFSPAgent(0, 4, 3, hidden_layers_sizes = [128, 128], reservoir_buffer_capacity = 32,
                     anticipatory_param = 0.1, seed = 905, device = "cpu")
    x = np.array([1., 0., 0.25, 1.], dtype = np.float32)
    legal = np.array([True, False, True])
    for _ in range(2):
        logits, action, p = agent._act(x, legal)
        expected, _, ref = spiel_nfsp.NFSP._act(agent, x, legal)
        assert torch.allclose(logits, expected, atol = 1e-6)
        assert np.allclose(p, ref, atol = 1e-6) and p[1] == 0 and legal[action]
        assert len(agent._predictions) == 1
        agent._optimizer.zero_grad()
        agent._avg_network(torch.from_numpy(x)[None])[0, 0].backward()
        agent._optimizer.step()
        assert not agent._predictions


def test_nfsp_repeats_evaluations_and_preserves_clock(tmp_path: Path):
    curves = []
    for i in range(2):
        cfg = build_config("nfsp", "kuhn_poker", 900, 300, {},
                           nfsp_min_buffer = 8, nfsp_batch_size = 8, nfsp_learn_every = 4,
                           nfsp_anticipatory = 0.5, nfsp_replay_capacity = 24, nfsp_reservoir_capacity = 16,
                           nfsp_target_update_every = 16, games_per_rollout = 8, tail_eval_rollouts = 2)
        assert run_nfsp(cfg, tmp_path / str(i))["games"] == 300
        curves.append(load_jsonl(tmp_path / str(i) / "rollouts.jsonl"))
    assert curves[0] == curves[1]
    assert [r["games"] for r in curves[0] if r["games"] > 240] == [256, 272, 288, 300]
    assert all(np.isfinite(r["exploitability"]) for r in curves[1])


@pytest.mark.parametrize("env", ["leduc_poker", "goofspiel4", "liars_dice"])
@measured_run
def test_psro_matrix_uses_sampled_payoffs_and_alternating_seats(env: str):
    game = load_game(env)
    scorer = make_scorer(game)
    torch.manual_seed(901)
    members = [frozen_actor(SmallMLP(*obs_and_action_size(game), 32), "cpu") for _ in range(2)]
    matches = MatrixMatches(TableCache(game), False)
    a, b = np.random.default_rng(902), np.random.default_rng(902)
    for start in (1, 0):
        expected = play_match(game, members[0], members[1], a, 101, scorer, start)
        assert matches.play(game, members, 0, 1, 101, b, scorer, start) == expected
        assert a.random() == b.random()
    assert current_ledger().algorithmic_total == 404


@pytest.mark.parametrize("env", ["abrupt_dark_hex", "abrupt_phantom_ttt"])
@measured_run
def test_psro_large_batch_counts_both_seats(env: str):
    game = load_game(env)
    members = [frozen_actor(SmallMLP(*obs_and_action_size(game), 8), "cpu") for _ in range(2)]
    matches = MatrixMatches(TableCache(game), True)
    for n in (1, 33):
        score = matches.play(game, members, 0, 1, n, np.random.default_rng(9), make_scorer(game), 1)
        assert 0 <= score <= 1
    assert current_ledger().algorithmic_total == 34 and not matches.cdfs


@pytest.mark.parametrize("method", ["psro", "psro_exact_br"])
def test_psro_budget_and_schedule_with_odd_remainder(tmp_path: Path, method: str):
    results = []
    for i in range(2):
        cfg = build_config(method, "kuhn_poker", 901, 513, {}, meta_games = 15,
                           games_per_rollout = 32, oracle_rollouts = 1)
        path = tmp_path / str(i)
        summary = run_psro(cfg, path)
        assert summary["games"] == sum(summary["breakdown"].values()) == 513
        results.append((summary["breakdown"], load_jsonl(path / "rollouts.jsonl")))
    assert results[0] == results[1]


@measured_run
def test_frozen_mixtures_hold_one_member_per_episode(monkeypatch: pytest.MonkeyPatch):
    from experiment.neural import matches
    game = load_game("abrupt_phantom_ttt")
    members = [frozen_actor(SmallMLP(*obs_and_action_size(game), 8), "cpu") for _ in range(2)]
    mixture = MixtureActor(members, np.array([0.25, 0.75]))
    original = matches._draw_members
    draws = []

    def draw(actor, n, rng):
        draws.append(original(actor, n, rng))
        return draws[-1]

    monkeypatch.setattr(matches, "_draw_members", draw)
    score = play_frozen(game, mixture, mixture, np.random.default_rng(717), 32, make_scorer(game))
    assert 0 <= score <= 1 and current_ledger().algorithmic_total == 32
    assert len(draws) == 2 and draws[0] != draws[1]
    assert all(len(row) == 32 and set(row) == set(members) for row in draws)


@pytest.mark.parametrize("mode", ["cpu", "cuda", "oom"])
def test_full_tree_policy_batches_preserve_legal_probabilities(mode: str, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("eas")
    from experiment.neural import exact_large
    if mode == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    monkeypatch.setattr(exact_large, "FORWARD_BATCH", 7)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: mode != "cpu")
    if mode == "oom":
        def unavailable(self):
            raise torch.cuda.OutOfMemoryError()

        monkeypatch.setattr(SmallMLP, "cuda", unavailable)
    # Exercise uneven batches without constructing the 30 GB tree.
    ev = exact_large.ExactEvaluator.__new__(exact_large.ExactEvaluator)
    rng = np.random.default_rng(6)
    states = rng.random((31, 108)) < 0.25
    legal = rng.random((31, 9)) < 0.5
    legal[:, 0] = True
    ev.infostates, ev.legal = (states, states), (legal, legal)
    net = SmallMLP(108, 9)
    with torch.no_grad():
        logits, _ = net(torch.from_numpy(states).float(), torch.from_numpy(legal))
        expected = logits.softmax(-1).numpy().astype(np.float64) * legal
        expected /= expected.sum(axis = 1, keepdims = True)
    result = ev.net_strategy(net, 0)
    ev._check(0, result)
    np.testing.assert_allclose(result, expected, atol = 1e-6)
    assert next(net.parameters()).device.type == "cpu"
