import numpy as np
import pytest

from experiment.core.estimator import LossEstimator
from experiment.core.pool import MIRROR_ID, OpponentPool, SamplingConfig
from experiment.core.pool_rules import CoDARRule, PFSPRule


def _pool(sampling: SamplingConfig | None = None, capacity: int = 8, freeze: bool = False) -> OpponentPool:
    return OpponentPool(CoDARRule(6.0), LossEstimator(), sampling or SamplingConfig(), capacity = capacity, freeze_field = freeze)


@pytest.mark.parametrize("size", [1, 448, 512])
def test_batch_preserves_opponents_importance_weights_and_rng(size: int):
    pool = _pool()
    for index, loss in enumerate((0.64, 0.53, 0.2, 0.71)):
        pool.add(str(index), None, "snapshot", initial_loss = loss)
    rng = np.random.default_rng(801)
    pool.begin_rollout(size)
    expected = [pool.sample(rng) for _ in range(size)]
    metrics = pool.end_rollout()
    batched = np.random.default_rng(801)
    pool.begin_rollout(size)
    assert pool.sample_batch(batched, size) == expected
    assert pool.end_rollout() == metrics
    assert batched.random() == rng.random()


def test_importance_ratios_recover_the_training_field():
    pool = _pool()
    pool.add("a", None, "oracle", initial_loss = 0.6)
    pool.add("b", None, "oracle", initial_loss = 0.4)
    plan = pool.begin_rollout(512)
    expected = np.array([p * plan.importance_ratio(i) if p else 0 for i, p in enumerate(plan.probs)])
    np.testing.assert_allclose(expected, plan.field)
    assert plan.field[-1] == 1.0 and np.isclose(plan.probs.sum(), 1.0)
    # 自博弈臂的下限保证 iw <= 1 / mirror_floor
    assert plan.importance_ratio(plan.probs.size - 1) <= 1.0 / 0.1 + 1e-12


def test_dual_sampling_gives_the_pool_more_games_than_field_sampling():
    shares = {}
    for base in ("dual", "field"):
        pool = _pool(SamplingConfig(base = base, detection = "none", eps = 0.0))
        pool.add("a", None, "oracle", initial_loss = 0.65)
        plan = pool.begin_rollout(512)
        shares[base] = 1.0 - plan.probs[-1]
    a = 1.0 - shares["dual"]
    assert shares["dual"] > shares["field"]
    assert np.isclose(shares["field"], (1 - a) / (2 - a))


def test_probe_floors_and_zero_field_members():
    pool = _pool()
    for i in range(4):
        pool.add(f"m{i}", None, "snapshot", initial_loss = 0.2)
    plan = pool.begin_rollout(512)
    assert np.all(plan.field[:-1] == 0.0)
    assert np.all(plan.probs[:-1] == 0)
    assert [n for _, n in pool.probe_plan(512)] == [16] * 4


def test_probes_rotate_and_never_consume_the_last_training_game():
    pool = _pool(capacity = 64)
    for i in range(64):
        pool.add(str(i), None, "external")
    assignments = [m.id for _ in range(2) for m, n in pool.probe_plan(512) if n == 2]
    assert assignments == pool.ids
    assert sum(n for _, n in pool.probe_plan(12)) == 10
    assert pool.probe_plan(1) == []


def test_sampling_records_and_estimates_update():
    pool = _pool(SamplingConfig(detection = "none"))
    pool.add("a", None, "oracle", initial_loss = 0.5)
    rng = np.random.default_rng(0)
    pool.begin_rollout(256)
    for _ in range(256):
        _member, arm, _iw = pool.sample(rng)
        pool.record(arm, 1.0)
    stats = pool.end_rollout()
    assert pool.estimator.losses(["a"])[0] > 0.5
    assert 0.0 < stats["ess_fraction"] <= 1.0


def test_eviction_prefers_zero_field_members_and_respects_protection():
    pool = _pool(capacity = 4)
    pool.add("strong", None, "oracle", initial_loss = 0.9)
    pool.add("weak", None, "snapshot", initial_loss = 0.1)
    pool.add("new", None, "snapshot", initial_loss = 0.1)
    pool.add("newer", None, "snapshot", initial_loss = 0.1)
    # 最近入池的两个受保护；未受保护的成员里先淘汰训练场系数为 0 的
    assert pool.add("newest", None, "oracle", initial_loss = 0.5) == ["weak"]
    with pytest.raises(ValueError):
        pool.add(MIRROR_ID, None, "oracle")


def test_freeze_field_keeps_outer_step_coefficients():
    pool = _pool(freeze = True)
    pool.add("a", None, "oracle", initial_loss = 0.7)
    first = pool.begin_rollout(64).field.copy()
    pool.end_rollout(exact_losses = {"a": 0.5})
    snapshot = pool.snapshot()
    np.testing.assert_allclose(snapshot["pool_field"], first[:-1])
    assert snapshot["pool_projected_field"] == [0.0]
    assert np.allclose(pool.begin_rollout(64).field, first)
    pool.end_rollout()
    pool.end_outer_step()
    assert pool.snapshot()["pool_field"] == [0.0]
    assert pool.begin_rollout(64).field[0] == 0.0


def test_snapshot_does_not_freeze_next_outer_step():
    pool = _pool(freeze = True)
    pool.add("a", None, "oracle", initial_loss = 0.5)
    assert pool.snapshot()["pool_field"] == [0.0]
    pool.add_observations("a", 64, 1.0)
    assert pool.begin_rollout(64).field[0] > 0.0


def test_estimator_uses_only_kappa_and_the_new_batch():
    est = LossEstimator(kappa = 16)
    est.add("a", 0.3)
    est.update("a", 4, 0.9)
    assert est.losses(["a"])[0] == pytest.approx(0.42)
    est.set_exact("a", 0.5)
    est.update("a", 16, 1.0)
    assert est.losses(["a"])[0] == 0.75


def test_pfsp_pool_has_no_zero_field_members():
    pool = OpponentPool(PFSPRule(2.0, 0.5), LossEstimator(), SamplingConfig(), capacity = 4)
    pool.add("a", None, "oracle", initial_loss = 0.3)
    plan = pool.begin_rollout(64)
    assert plan.field[0] > 0.0 and np.isclose(plan.field.sum(), 1.0)
