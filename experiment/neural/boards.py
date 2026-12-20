"""Batched dynamics for the two abrupt 3x3 games. Only the acting player sees the result of an attempt."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

from experiment.neural.envs import load_game

_GAMES = ("abrupt_dark_hex", "abrupt_phantom_ttt")


@lru_cache(maxsize = 1)
def _supported() -> dict[str, str]:
    # Restrict this path to exactly the two OpenSpiel specifications in the protocol.
    return {str(load_game(name)): name for name in _GAMES}


def _connects(bits: int) -> bool:
    """Hex connection from the top edge to the bottom edge."""
    reached = bits & 0b111
    while reached:
        left = reached & 0b110110110
        right = reached & 0b011011011
        neighbors = (reached << 3) | (reached >> 3) | (left >> 1) | (right << 1) | (left << 2) | (right >> 2)
        expanded = reached | (neighbors & bits)
        if reached == expanded:
            break
        reached = expanded
    return bool(reached & 0b111000000)


@lru_cache(maxsize = 2)
def _wins(hex_board: bool) -> np.ndarray:
    # Every possible set of stones for one player fits in a 9-bit integer.
    if hex_board:
        vertical = np.array([_connects(i) for i in range(512)])
        transposed = [sum(((i >> j) & 1) << (3 * (j % 3) + j // 3) for j in range(9)) for i in range(512)]
        return np.stack([vertical, vertical[transposed]])
    lines = (7, 56, 448, 73, 146, 292, 273, 84)
    won = np.array([any(i & line == line for line in lines) for i in range(512)])
    return np.stack([won, won])


class AbruptBatch:
    """All live episodes alternate turns in lockstep, including after failed attempts."""

    @classmethod
    def for_game(cls, game: Any, n: int) -> AbruptBatch | None:
        if game.num_distinct_actions() != 9:
            return None
        env = _supported().get(str(game))
        return cls(env, n) if env else None

    def __init__(self, env: str, n: int):
        if env not in _GAMES:
            raise ValueError(env)
        self.hex_board = env == "abrupt_dark_hex"
        self.wins = _wins(self.hex_board)
        self.ply = 0
        self.live = np.arange(n)
        self.moves = np.empty(n, dtype = np.int64)
        self.payoffs = np.zeros((n, 2), dtype = np.float32)
        self.stones = np.zeros((2, n), dtype = np.int16)
        self.legal = np.ones((2, n, 9), dtype = bool)
        # The board prefix is followed by nine one-hot vectors of own attempts.
        self.prefix = 81 if self.hex_board else 27
        self.obs = np.zeros((2, n, self.prefix + 81), dtype = np.float32)
        if self.hex_board:
            self.obs[:, :, 4:81:9] = 1
        else:
            self.obs[:, :, :9] = 1

    @property
    def player(self) -> int:
        return self.ply % 2

    def inputs(self, ids: list[int] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Advanced indexing takes a snapshot. Later moves must not alter PPO trajectories.
        return self.obs[self.player, ids], self.legal[self.player, ids]

    def advance(self) -> None:
        p, ids = self.player, self.live
        cells = self.moves[ids]
        if np.any((cells < 0) | (cells >= 9)) or not self.legal[p, ids, cells].all():
            raise ValueError("illegal move in abrupt game")
        # A legal attempt succeeds iff the opponent has never tried that cell.
        success = self.legal[1 - p, ids, cells]
        self.legal[p, ids, cells] = False
        self.stones[p, ids] |= success << cells
        owner = np.where(success, p, 1 - p)
        view = self.obs[p]
        view[ids, self.prefix + self.ply // 2 * 9 + cells] = 1
        if self.hex_board:
            view[ids, 9 * cells + 4] = 0
            view[ids, 9 * cells + 5 - 2 * owner] = 1
        else:
            view[ids, cells] = 0
            view[ids, 18 - 9 * owner + cells] = 1
        won = self.wins[p, self.stones[p, ids]]
        self.payoffs[ids[won], p] = 1
        self.payoffs[ids[won], 1 - p] = -1
        full = (self.stones[0, ids] | self.stones[1, ids]) == 511
        self.live = ids[~(won | full)]
        self.ply += 1
