"""OpenSpiel 2.0.2 NFSP accelerators. Keep step(), both learners and their clocks upstream."""
from __future__ import annotations

from bisect import bisect_right
from typing import Any

import numpy as np
import torch
from open_spiel.python import rl_environment
from open_spiel.python.pytorch import nfsp as nfsp_mod


class _Replay:
    """Columnar replay, with uniform ordered minibatches drawn without replacement."""

    def __init__(self, capacity: int, sample: Any):
        self.capacity = capacity
        self.experience = type(sample)(*(np.empty((capacity, *x.shape), x.dtype) for x in sample))
        self.count = 0
        # Use a separate deterministic stream. RandomState.choice permutes the entire
        # buffer even for 128 samples. Generator.choice uses a sparse draw for large N.
        self.rng = np.random.default_rng(np.random.randint(2 ** 31))

    @classmethod
    def init(cls, capacity: int, experience: Any) -> _Replay:
        return cls(capacity, experience)

    def __len__(self) -> int:
        return min(self.count, self.capacity)

    def _index(self) -> int:
        return self.count % self.capacity

    def append(self, experience: Any) -> None:
        index = self._index()
        self.count += 1
        if index < self.capacity:
            for column, value in zip(self.experience, experience):
                column[index] = value

    def sample(self, num_samples: int) -> Any:
        ids = self.rng.choice(len(self), size = num_samples, replace = False)
        return type(self.experience)(*(column[ids] for column in self.experience))


class _Reservoir(_Replay):
    def _index(self) -> int:
        if self.count < self.capacity:
            return self.count
        return int(self.rng.integers(self.count + 1))


class _ChanceSampler(rl_environment.ChanceEventSampler):
    """Reuse the cumulative probabilities, keeping OpenSpiel's seeded RandomState."""

    def __init__(self):
        super().__init__()
        self.distributions: dict[str, tuple[tuple[int, ...], list[float]]] = {}

    def __call__(self, state: Any) -> int:
        key = state.history_str()
        if key not in self.distributions:
            actions, probs = zip(*state.chance_outcomes())
            cdf = np.cumsum(probs, dtype = np.float64)
            self.distributions[key] = actions, (cdf / cdf[-1]).tolist()
        actions, cdf_list = self.distributions[key]
        return actions[bisect_right(cdf_list, self._rng.random_sample())]


class CachedEnvironment(rl_environment.Environment):
    """Use OpenSpiel transitions, caching only small trees and repeated initial deals."""

    def __init__(self, game: Any):
        super().__init__(game, chance_event_sampler = _ChanceSampler())
        if not super().is_turn_based:
            raise ValueError("NFSP requires a turn-based game")
        self._small = game.get_type().short_name in ("kuhn_poker", "leduc_poker") or "num_cards=4" in str(game)
        self._steps: dict[str, Any] = {}
        self._deals: dict[str, Any] = {}

    @property
    def is_turn_based(self) -> bool:
        return True

    def reset(self) -> Any:
        self._should_reset = False
        self._state = self._game.new_initial_state()
        self._sample_external_events()
        key = self._state.history_str()
        if key not in self._deals:
            step = super().get_time_step()
            self._deals[key] = step._replace(step_type = rl_environment.StepType.FIRST, rewards = None, discounts = None)
        return self._deals[key]

    def get_time_step(self) -> Any:
        if not self._small:
            return super().get_time_step()
        assert self._state is not None
        key = self._state.history_str()
        if key not in self._steps:
            self._steps[key] = super().get_time_step()
        step = self._steps[key]
        self._should_reset = step.last()
        return step


class NFSPAgent(nfsp_mod.NFSP):
    """Cache average-policy predictions only while the weights remain unchanged."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, replay_buffer_class = _Reservoir, **kwargs)
        # NFSP does not forward its buffer class to the inner DQN. Install the
        # ring buffer before DQN consumes the first transition.
        dqn: Any = self._rl_agent
        dqn._replay_buffer_class = _Replay
        self._predictions: dict[tuple[bytes, bytes], tuple[Any, np.ndarray, list[float]]] = {}
        # CPU views share storage with the OpenSpiel MLP. The optimizer updates
        # parameters in place. Discard all cached outputs after every update.
        modules: list[Any] = [m for m in self._avg_network.modules() if not list(m.children())]
        linear, relu = torch.nn.Linear, torch.nn.ReLU
        if ([type(m) for m in modules] != [linear, relu, linear, relu, linear]
                or self._device.type != "cpu" or any(m.bias is None for m in modules[::2])):
            raise ValueError("NFSP requires the OpenSpiel CPU Linear/ReLU/Linear/ReLU/Linear MLP")
        self._layers = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in modules[::2]]
        self._optimizer.register_step_post_hook(self._invalidate)

    def _invalidate(self, *_: Any) -> None:
        self._predictions.clear()

    def _act(self, info_state: np.ndarray, legal_actions: np.ndarray) -> tuple[Any, int, np.ndarray]:
        obs = np.asarray(info_state, dtype = np.float32)
        key = obs.tobytes(), legal_actions.tobytes()
        if key not in self._predictions:
            x = obs
            for w, b in self._layers[:-1]:
                x = np.maximum(w @ x + b, 0)
            w, b = self._layers[-1]
            logits = w @ x + b
            masked = np.where(legal_actions, logits, -np.inf)
            probs = np.exp(masked - masked.max())
            probs /= probs.sum()
            cdf = np.cumsum(probs, dtype = np.float64)
            if not np.isfinite(cdf[-1]) or cdf[-1] <= 0:
                raise ValueError("Invalid NFSP action probabilities")
            cdf /= cdf[-1]
            self._predictions[key] = torch.from_numpy(logits), probs, cdf.tolist()
        values, probs, cumulative = self._predictions[key]
        return values, bisect_right(cumulative, np.random.random()), probs
