"""生成训练轨迹与评估对局；每完成一局都记入预算账本。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from experiment.neural.budget import count_game
from experiment.neural.envs import Scorer, information_tensor, legal_mask
from experiment.neural.policies import MixtureActor, TorchActor
from experiment.neural.ppo import PPOLearner, Step

MAX_ACTIONS = 2000


class _Node:
    """Lazy transition trie for the three small trees. Large games only keep live states."""
    def __init__(self, state: Any, width: int, cache: bool):
        self.state = state
        self.width = width
        self.children: dict[int, _Node] | None = {} if cache else None
        self.terminal = state.is_terminal()
        self.player = int(state.current_player())
        self.chance = state.is_chance_node()
        if self.chance:
            actions, probs = zip(*state.chance_outcomes())
            self.actions = actions
            self.cdf = np.cumsum(probs)
            self.cdf[-1] = 1
        elif not self.terminal:
            self.obs = np.asarray(information_tensor(state, self.player), dtype = np.float32)
            self.mask = np.asarray(legal_mask(state, self.player, width), dtype = np.bool_)

    def child(self, action: int) -> _Node:
        if self.children is None:
            self.state.apply_action(action)
            return _Node(self.state, self.width, False)
        if action not in self.children:
            self.children[action] = _Node(self.state.child(action), self.width, True)
        return self.children[action]


_ROOTS: dict[str, _Node] = {}


@dataclass
class Match:
    opponent: Any
    seat: int
    iw: float = 1.0
    mirror: bool = False


@torch.no_grad()
def play_batch(game: Any, learner: PPOLearner, matches: list[Match], rng: np.random.Generator,
               scorer: Scorer, *, both_seats: bool = False, shaping: bool = False,
               record: bool = True) -> tuple[list[Step], list[float]]:
    """Advance independent games in lockstep. A mixture draws one component per game."""
    small = game.get_type().short_name in ("leduc_poker", "kuhn_poker") or "goofspiel(" in str(game) and "num_cards=4" in str(game)
    if small:
        key = str(game)
        if key not in _ROOTS:
            _ROOTS[key] = _Node(game.new_initial_state(), game.num_distinct_actions(), True)
        nodes = [_ROOTS[key]] * len(matches)
    else:
        nodes = [_Node(game.new_initial_state(), game.num_distinct_actions(), False) for _ in matches]
    opponents = []
    for match in matches:
        actor = match.opponent
        while isinstance(actor, MixtureActor):
            actor = actor.actors[int(rng.choice(len(actor.actors), p = actor.weights))]
        opponents.append(actor)
    histories: list[tuple[list[Step], list[Step]]] = [([], []) for _ in matches]
    carried = np.zeros((len(matches), 2))
    for _ in range(MAX_ACTIONS):
        groups: dict[Any, list[int]] = {}
        for i, node in enumerate(nodes):
            while node.chance:
                node = node.child(int(node.actions[np.searchsorted(node.cdf, rng.random(), side = "right")]))
                nodes[i] = node
            if not node.terminal:
                actor = None if node.player == matches[i].seat else opponents[i]
                groups.setdefault(actor, []).append(i)
        if not groups:
            break
        for actor, ids in groups.items():
            if actor is not None and not isinstance(actor, TorchActor):
                for i in ids:
                    node = nodes[i]
                    nodes[i] = node.child(int(actor.act(node.state, node.player, node.width, rng)))
                continue
            model = learner.net if actor is None else actor.net
            device = learner.device if actor is None else actor.device
            # Frozen networks may be revisited thousands of times. Cache only small trees.
            if isinstance(actor, TorchActor) and small and not any(matches[i].mirror for i in ids):
                missing = list(dict.fromkeys(nodes[i] for i in ids if nodes[i] not in actor.cdf_cache))
                if missing:
                    o = torch.as_tensor(np.stack([v.obs for v in missing]), device = device)
                    m = torch.as_tensor(np.stack([v.mask for v in missing]), device = device)
                    probs = model(o, m)[0].softmax(-1).cpu().numpy()
                    cdfs = np.cumsum(probs, axis = 1, dtype = np.float64)
                    cdfs /= cdfs[:, -1:]
                    actor.cdf_cache.update(zip(missing, cdfs))
                for i in ids:
                    node = nodes[i]
                    nodes[i] = node.child(int(np.searchsorted(actor.cdf_cache[node], rng.random(), side = "right")))
                continue
            obs = torch.as_tensor(np.stack([nodes[i].obs for i in ids]), device = device)
            mask = torch.as_tensor(np.stack([nodes[i].mask for i in ids]), device = device)
            logits, values = model(obs, mask)
            logp = logits.log_softmax(-1)
            actions = torch.multinomial(logp.exp(), 1)
            chosen = logp.gather(1, actions).flatten()
            deltas = torch.zeros_like(chosen)
            anchor = learner.anchor
            if shaping and anchor is not None and any(matches[i].mirror for i in ids):
                ref = anchor(obs, mask)[0].log_softmax(-1)
                deltas = chosen - ref.gather(1, actions).flatten()
            for i, action, lp, value, delta in zip(ids, actions.flatten().tolist(), chosen.tolist(),
                                                     values.tolist(), deltas.tolist()):
                node, match = nodes[i], matches[i]
                seat = node.player
                dual = both_seats and match.mirror and match.opponent is None
                if record and (seat == match.seat or dual):
                    factor = 0.5 if dual else 1.0
                    histories[i][seat].append(Step(node.obs, node.mask, action, lp, value, 0, False,
                                                   match.iw * factor, float(carried[i, seat]), factor))
                    carried[i, seat] = 0
                if shaping and match.mirror:
                    other = histories[i][1 - seat]
                    if other:
                        other[-1].opponent_log_ratio += delta
                    else:
                        carried[i, 1 - seat] += delta
                nodes[i] = node.child(action)
    steps, scores = [], []
    for node, match, history in zip(nodes, matches, histories):
        if not node.terminal:
            raise RuntimeError(f"episode exceeded {MAX_ACTIONS} actions")
        count_game()
        returns = list(node.state.returns())
        scores.append(scorer(returns, match.seat))
        for seat, trajectory in enumerate(history):
            if trajectory:
                trajectory[-1].reward = scorer(returns, seat)
                trajectory[-1].done = True
                steps.extend(trajectory)
    return steps, scores


def play_episode(game: Any, learner: PPOLearner, opponent: Any, rng: np.random.Generator, iw: float,
                 scorer: Scorer, mirror: bool) -> tuple[list[Step], float]:
    steps, scores = play_batch(game, learner, [Match(opponent, int(rng.integers(2)), iw, mirror)], rng, scorer,
                               shaping = mirror and learner.anchor is not None)
    return steps, scores[0]


def play_match(game: Any, actor_a: Any, actor_b: Any, rng: np.random.Generator, episodes: int, scorer: Scorer,
               start_seat: int = 0) -> float:
    """actor_a 对 actor_b 的平均得分，座位轮流交换。"""
    n_actions = int(game.num_distinct_actions())
    total = 0.0
    for ep in range(episodes):
        for actor in (actor_a, actor_b):
            if hasattr(actor, "reset_episode"):
                actor.reset_episode()
        state = game.new_initial_state()
        seat_a = (ep + start_seat) % 2
        for _ in range(MAX_ACTIONS):
            if state.is_terminal():
                break
            if state.is_chance_node():
                actions, probs = zip(*state.chance_outcomes())
                state.apply_action(int(rng.choice(actions, p = probs)))
                continue
            player = int(state.current_player())
            actor = actor_a if player == seat_a else actor_b
            state.apply_action(int(actor.act(state, player, n_actions, rng)))
        if not state.is_terminal():
            raise RuntimeError(f"match exceeded {MAX_ACTIONS} actions")
        count_game()
        total += scorer(list(state.returns()), seat_a)
    return total / max(episodes, 1)
