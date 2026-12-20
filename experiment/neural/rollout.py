"""Independent paired probes and weighted on-policy training batches."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from experiment.core.pool import MIRROR_ID, Member, OpponentPool
from experiment.neural.budget import game_kind
from experiment.neural.envs import Scorer
from experiment.neural.play import Match, play_batch
from experiment.neural.ppo import PPOLearner, Step


@dataclass
class RolloutData:
    steps: list[Step]
    scores: list[float]
    field_mass: float
    training: dict[str, Any]
    probes: int


def _probe(game: Any, learner: PPOLearner, pool: OpponentPool, allocation: list[tuple[Member, int]],
           rng: np.random.Generator, scorer: Scorer) -> None:
    matches = [Match(m.policy, j % 2) for m, count in allocation for j in range(count)]
    with game_kind("probe"):
        _, scores = play_batch(game, learner, matches, rng, scorer, record = False)
    start = 0
    for member, count in allocation:
        pool.add_observations(member.id, count, 1 - float(np.mean(scores[start:start + count])))
        start += count


def collect_rollout(game: Any, learner: PPOLearner, pool: OpponentPool | None, mirror_snapshot: Any,
                    rng: np.random.Generator, scorer: Scorer, games: int, *, both_seats: bool = True,
                    shaping: bool = False, exact: dict[str, float] | None = None,
                    normalize_field: bool = False) -> RolloutData:
    allocation = pool.probe_plan(games) if pool else []
    probes = sum(n for _, n in allocation)
    if pool and allocation and pool.sampling.detection == "probe":
        _probe(game, learner, pool, allocation, rng, scorer)
    training: dict[str, Any] = {}
    mass = 1.0
    if pool:
        # For the exact-loss control, spend the same probe budget but use current truth.
        for member, loss in (exact or {}).items():
            pool.estimator.set_exact(member, loss)
        plan = pool.begin_rollout(games - probes)
        training = dict(pool_train_ids = plan.ids, pool_train_est = pool.estimator.losses(plan.ids).tolist(),
                        pool_train_field = plan.field[:-1].tolist(), pool_train_probs = plan.probs.tolist(),
                        pool_train_mass = plan.field_mass, probes_by_id = {m.id: n for m, n in allocation})
        mass = plan.field_mass
    matches = []
    arms = []
    seats = rng.integers(2, size = games - probes)
    opponents = pool.sample_batch(rng, len(seats)) if pool else [(None, MIRROR_ID, 1.0)] * len(seats)
    for seat, (member, arm, iw) in zip(seats, opponents):
        arms.append(arm)
        matches.append(Match(member.policy if member else mirror_snapshot, int(seat),
                             iw / mass if normalize_field else iw, member is None))
    steps, scores = play_batch(game, learner, matches, rng, scorer, both_seats = both_seats, shaping = shaping)
    if pool:
        for arm, score in zip(arms, scores):
            pool.record(arm, 1 - score)
        if allocation and pool.sampling.detection == "post":
            _probe(game, learner, pool, allocation, rng, scorer)
    return RolloutData(steps, scores, 1.0 if normalize_field else mass, training, probes)
