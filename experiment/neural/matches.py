"""Scoring frozen opponents for PSRO, round robins and historical matches."""
from __future__ import annotations

from bisect import bisect_right
from typing import Any

import numpy as np
import torch

from experiment.neural.boards import AbruptBatch
from experiment.neural.budget import count_game
from experiment.neural.envs import Scorer
from experiment.neural.evals import TableCache
from experiment.neural.play import cached_root, play_match
from experiment.neural.policies import MixtureActor, TorchActor


class MatrixMatches:
    """One sampler per PSRO run. Member indices never change in the growing population."""

    def __init__(self, cache: TableCache, large: bool):
        self.cache = cache
        self.large = large
        self.cdfs: dict[int, np.ndarray] = {}
        self.rows: dict[str, int] = {}
        self.node_rows: dict[Any, int] = {}
        self.chance: dict[str, tuple[tuple[int, ...], np.ndarray]] = {}

    def _cdf(self, index: int, actor: Any) -> np.ndarray:
        if index not in self.cdfs:
            table = self.cache.get(str(index), actor)
            self.rows = table.state_lookup
            # Reuse the evaluated policies, never substitute exact expected payoffs.
            cdf = np.cumsum(table.action_probability_array, axis = 1, dtype = np.float64)
            cdf /= cdf[:, -1:]
            self.cdfs[index] = cdf
        return self.cdfs[index]

    def play(self, game: Any, members: list[Any], i: int, j: int, n: int,
             rng: np.random.Generator, scorer: Scorer, start_seat: int) -> float:
        if self.large:
            return play_frozen(game, members[i], members[j], rng, n, scorer, start_seat)
        policies = (self._cdf(i, members[i]), self._cdf(j, members[j]))
        root = cached_root(game)
        total = 0.0
        for episode in range(n):
            seat = (start_seat + episode) % 2
            if root is not None:
                node = root
                while not node.terminal:
                    if node.chance:
                        action = node.actions[bisect_right(node.cdf, rng.random())]
                    else:
                        if node not in self.node_rows:
                            self.node_rows[node] = self.rows[node.state.information_state_string(node.player)]
                        row = self.node_rows[node]
                        action = bisect_right(policies[seat ^ node.player][row], rng.random())
                    node = node.child(action)
                state = node.state
            else:
                # Liar's Dice has too many histories to cache the full transition tree.
                state = game.new_initial_state()
                while not state.is_terminal():
                    if state.is_chance_node():
                        key = state.history_str()
                        if key not in self.chance:
                            actions, probs = zip(*state.chance_outcomes())
                            cdf = np.cumsum(probs, dtype = np.float64)
                            self.chance[key] = actions, cdf / cdf[-1]
                        actions, cdf = self.chance[key]
                        action = actions[bisect_right(cdf, rng.random())]
                    else:
                        player = state.current_player()
                        row = self.rows[state.information_state_string(player)]
                        action = bisect_right(policies[seat ^ player][row], rng.random())
                    state.apply_action(action)
            total += scorer(state.returns(), seat)
            count_game()
        return total / n


def _draw_members(actor: TorchActor | MixtureActor, n: int, rng: np.random.Generator) -> list[TorchActor]:
    # A PSRO mixture draws its member once for the entire episode, including
    # when both seats draw from the same mixture.
    if isinstance(actor, MixtureActor):
        ids = rng.choice(len(actor.actors), size = n, p = actor.weights)
        return [actor.actors[i] for i in ids]
    return [actor] * n


@torch.no_grad()
def play_frozen(game: Any, first: TorchActor | MixtureActor, second: TorchActor | MixtureActor,
                rng: np.random.Generator, n: int, scorer: Scorer, start_seat: int = 0) -> float:
    """Advance live games in parallel, batching by the frozen network on move."""
    boards = AbruptBatch.for_game(game, n) if n >= 8 else None
    if boards is None:
        return play_match(game, first, second, rng, n, scorer, start_seat)
    actors = (_draw_members(first, n, rng), _draw_members(second, n, rng))
    while len(boards.live):
        groups: dict[TorchActor, list[int]] = {}
        player = boards.player
        for episode in boards.live.tolist():
            seat = (start_seat + episode) % 2
            actor = actors[seat ^ player][episode]
            groups.setdefault(actor, []).append(episode)
        for actor, ids in groups.items():
            x, legal = boards.inputs(ids)
            logits, _ = actor.net(torch.as_tensor(x, device = actor.device), torch.as_tensor(legal, device = actor.device))
            cdf = logits.softmax(-1).cumsum(-1, dtype = torch.float64).cpu().numpy()
            cdf /= cdf[:, -1:]
            boards.moves[ids] = (cdf <= rng.random((len(ids), 1))).sum(axis = 1)
        boards.advance()
    total = 0.0
    for episode, returns in enumerate(boards.payoffs.tolist()):
        count_game()
        total += scorer(returns, (start_seat + episode) % 2)
    return total / n
