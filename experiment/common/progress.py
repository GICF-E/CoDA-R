"""Parent-owned experiment display. Workers only write their own advisory counter."""
from __future__ import annotations

import heapq
import os
import shutil
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from statistics import median
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from experiment.common.runner import CellSpec

# Each process executes only one cell at a time. No pipes, locks or disk I/O per game.
_counter: Any = None


@contextmanager
def counting(counter: Any) -> Iterator[None]:
    global _counter
    previous, _counter = _counter, counter
    try:
        yield
    finally:
        _counter = previous


def advance(n: int = 1) -> None:
    if _counter is not None:
        _counter.value += n


def duration(seconds: float | None) -> str:
    if seconds is None:
        return "--:--:--"
    minutes, secs = divmod(max(0, round(seconds)), 60)
    return f"{minutes // 60:02}:{minutes % 60:02}:{secs:02}"


@dataclass
class Job:
    stage: str
    label: str
    env: str
    unit: str
    budget: int
    state: str = "waiting"
    elapsed: float = 0
    started: float = 0
    counter: Any = None
    algorithm: str = ""

    @classmethod
    def from_spec(cls, spec: CellSpec) -> Job:
        p = spec.payload
        cfg = p.get("config", {})
        env = cfg.get("env", p.get("env", ""))
        stage = "Train"
        if "phase" in p:
            stage = f"P{p['phase']}"
        elif "tune_stage" in p:
            stage = f"Tune {p['tune_stage']}"
        elif p.get("role") == "prep" or "legacy" in p or "distill_steps" in p:
            stage = "Prep"
        label = spec.name
        if cfg and "seed" in cfg:
            game = env.replace("leduc_poker", "Leduc").replace("goofspiel", "Goof")
            label = f"{game} s{cfg['seed']} {cfg.get('label', '')}"
        if "fractions" in p and "train" in p:
            count = len(p["fractions"])
            if isinstance(p["train"], list):
                return cls(stage, label, env, "eval", count * len(p["train"]))
            return cls(stage, label, env, "games", count * (count - 1) // 2 * p["games"])
        if "legacy" in p:
            return cls(stage, label, env, "games", sum(c["budget"] for c in p["legacy"]))
        if "budget" in cfg:
            return cls(stage, label, env, "games", cfg["budget"], algorithm = cfg.get("algorithm", ""))
        if "iterations" in p:
            fits = 1 + (len(p["bands"]) if "_hole-prep_" in spec.name else 0)
            return cls(stage, label, env, "steps", p["iterations"] + fits * p.get("steps", p.get("distill_steps", 0)))
        if "seeds" in p:
            return cls(stage, label, env, "seeds", len(p["seeds"]))
        return cls(stage, label, env, "cell", 1)

    @property
    def seen(self) -> int:
        return self.counter.value if self.counter is not None else 0

    @property
    def fraction(self) -> float:
        if self.state == "done":
            return 1.0
        # The last evaluation, update and result write may still be in flight.
        return min(0.999, self.seen / max(self.budget, 1)) if self.state == "running" else 0.0


def _rate_keys(j: Job) -> tuple[tuple[str, ...], ...]:
    # PPO games and NFSP games can have very different wall-clock costs.
    return ((j.unit, j.env, j.stage, j.algorithm), (j.unit, j.env, j.algorithm),
            (j.unit, j.env, j.stage), (j.unit, j.env), (j.unit,))


def forecast(jobs: list[Job], workers: int, now: float) -> dict[str, float | None]:
    """Simulate the shared FIFO queue, including the prep barrier and active workers."""
    samples: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for j in jobs:
        if j.state == "done" and j.elapsed > 0:
            rate = j.elapsed / max(1, j.budget)
        elif j.state == "running" and j.fraction >= 0.02 and now > j.started:
            rate = (now - j.started) / max(1, j.seen)
        else:
            continue
        for key in _rate_keys(j):
            samples[key].append(rate)
    rates = {key: median(values) for key, values in samples.items()}
    ends: dict[str, float | None] = {j.stage: 0.0 for j in jobs}
    slots = [0.0] * workers
    # P1/P2/P3 run concurrently, unlike preparation or the two tuning rounds.
    for before_training in (True, False):
        queue = [j for j in jobs if (j.stage in ("Prep", "Tune 1")) == before_training and j.state != "done"]
        for j in sorted(queue, key = lambda j: j.state != "running"):
            rate = next((rates[key] for key in _rate_keys(j) if key in rates), None)
            if j.state in ("interrupted", "failed") or rate is None:
                ends[j.stage] = None
                continue
            if j.fraction >= 0.02:
                rate = (now - j.started) / max(1, j.seen)
            remaining = rate * max(1, j.budget - j.seen)
            finish = slots[0] + remaining
            heapq.heapreplace(slots, finish)
            if ends[j.stage] is not None:
                ends[j.stage] = max(ends[j.stage] or 0, finish)
        slots = [max(slots)] * workers
    return ends


def _bar(label: str, fraction: float, count: str, eta: float | None, width: int, names: int = 9) -> str:
    percent = min(99.9, fraction * 100) if fraction < 1 else 100
    if width < 55:
        tail = f" {percent:5.1f}% ETA {duration(eta)}"
        return f"{label[:max(1, width - len(tail))]}{tail}"
    names = max(4, min(names, width - len(count) - 35))
    n = max(3, min(24, width - names - len(count) - 26))
    filled = int(n * fraction)
    return (f"{label[:names]:<{names}} [{'#' * filled}{'-' * (n - filled)}] "
            f"{percent:5.1f}% {count} ETA {duration(eta)}")


class Progress:
    def __init__(self, name: str, workers: int, stream: TextIO | None = None, group: tuple[int, int] = (1, 1),
                 limited: bool = False):
        # Windows hosts can inherit TERM=dumb even when ConPTY supports cursor movement.
        if os.name == "nt" and stream is None and sys.stderr.isatty():
            try:
                from colorama import just_fix_windows_console
                just_fix_windows_console()
            except ImportError:
                pass
        self.stream = stream or sys.stderr
        self.tty = self.stream.isatty() and (os.name == "nt" or os.environ.get("TERM") != "dumb")
        self.name, self.workers, self.group = name, workers, group
        self.limited = limited
        self.jobs: dict[str, Job] = {}
        self.started = time.monotonic()
        self._lines = 0
        self._last_frame: list[str] = []
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target = self._refresh, daemon = True)

    def __enter__(self) -> Progress:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join()
        if exc[0] is not None:
            for j in self.jobs.values():
                if j.state == "running":
                    j.state, j.counter = "interrupted", None
        self.draw()

    def _refresh(self) -> None:
        while not self._stop.wait(1 if self.tty else 30):
            self.draw()

    def plan(self, specs: list[CellSpec], records: dict[str, dict[str, Any]], *, snapshot: bool = False) -> None:
        with self._lock:
            if specs and specs[0].payload.get("tune_stage") == 2:
                self.jobs = {cid: job for cid, job in self.jobs.items() if not cid.startswith("reserve/")}
            for spec in specs:
                cid = spec.cell_id
                if cid in self.jobs:
                    continue
                job = self.jobs[cid] = Job.from_spec(spec)
                record = records.get(cid, {})
                if record.get("status") == "done":
                    job.state, job.elapsed = "done", record.get("elapsed_s", 0)
                elif snapshot and record.get("status") == "error":
                    job.state = "failed"

    def reserve_tuning(self, envs: tuple[str, ...], per_env: int, budget: int) -> None:
        # The number of finalists is known before the winning configurations are.
        with self._lock:
            for env in envs:
                for i in range(per_env):
                    self.jobs[f"reserve/{env}/{i}"] = Job("Tune 2", "", env, "games", budget)

    def start(self, cid: str, counter: Any) -> None:
        with self._lock:
            job = self.jobs[cid]
            job.started, job.counter, job.state = time.monotonic(), counter, "running"

    def finish(self, cid: str, result: dict[str, Any]) -> None:
        with self._lock:
            job = self.jobs[cid]
            job.counter = None
            job.state = "done" if result["status"] == "done" else "failed"
            job.elapsed = time.monotonic() - job.started

    def steps(self, names: tuple[str, ...], budget: int = 1) -> Iterator[str]:
        """Serial checks and round robins do not write a cell ledger."""
        with self._lock:
            self.workers = 1
            for name in names:
                self.jobs[name] = Job("Train", name, "", "games" if budget > 1 else "step", budget)
        for name in names:
            counter = SimpleNamespace(value = 0) if budget > 1 else None
            self.start(name, counter)
            self.draw()
            with counting(counter):
                yield name
            self.finish(name, {"status": "done"})

    def lines(self, width: int, height: int, *, snapshot: bool = False) -> list[str]:
        now = time.monotonic()
        # Snapshot each shared integer once so totals, bars and ETA agree.
        jobs = [replace(j, counter = SimpleNamespace(value = j.seen)) if j.state == "running" else j
                for j in self.jobs.values()]
        if not jobs:
            return []
        active = [j for j in jobs if j.state == "running"]
        failed = sum(j.state == "failed" for j in jobs)
        ends = forecast(jobs, self.workers, now)
        eta = None if None in ends.values() else max(t or 0 for t in ends.values())
        title = f"{self.name} | {len(active)}/{self.workers} active | elapsed {duration(now - self.started)}"
        if snapshot:
            title = f"{self.name} | saved results"
        if any(j.state == "interrupted" for j in jobs):
            title += " | interrupted"
        if failed:
            title += f" | {failed} failed"
        if self.limited:
            title += " | ETA for full plan"
        elif eta and width < 75:
            title += time.strftime(" | ~%H:%M", time.localtime(time.time() + eta))
        elif eta:
            title += time.strftime(" | finish ~%m-%d %H:%M", time.localtime(time.time() + eta))
        rows = [title]
        i, n = self.group
        if n > 1:
            fraction = (i - 1 + sum(j.fraction for j in jobs) / len(jobs)) / n
            rows.append(_bar("Group", fraction, f"experiment {i}/{n}", None, width).split(" ETA ")[0])
        stages = sorted(ends, key = lambda s: (s != "Prep", s))
        for name, part, remaining in [("Total", jobs, eta)] + [
                (s, [j for j in jobs if j.stage == s], ends[s]) for s in stages if len(stages) > 1]:
            done = sum(j.state == "done" for j in part)
            rows.append(_bar(name, sum(j.fraction for j in part) / len(part), f"{done}/{len(part)}", remaining, width))
        room = max(1, height - len(rows) - 2)
        if len(active) > room:
            page = int((now - self.started) // 6) % ((len(active) + room - 1) // room)
            rows.append(f"Workers {page * room + 1}-{min(len(active), (page+1)*room)} of {len(active)} (rotating)")
            active = active[page * room:(page + 1) * room]
        for j in active:
            remaining = (now - j.started) * (j.budget - j.seen) / j.seen if 0.02 <= j.fraction and j.seen < j.budget else None
            rows.append(_bar(j.label, j.fraction, f"{j.seen}/{j.budget} {j.unit}", remaining, width, 35))
        return [line[:width] for line in rows]

    def _clear(self) -> None:
        if self._lines:
            self.stream.write(f"\033[{self._lines}A\r\033[J")
            self._lines = 0

    def message(self, text: str) -> None:
        with self._lock:
            self._clear()
            self._last_frame = []
            print(text, file = self.stream, flush = True)

    def draw(self) -> None:
        with self._lock:
            width, height = shutil.get_terminal_size((110, 32)) if self.tty else (120, 12)
            rows = self.lines(width - 1, height)
            if rows and self._last_frame != rows:
                self._last_frame = rows
                self._clear()
                print("\n".join(rows), file = self.stream, flush = True)
                self._lines = len(rows) if self.tty else 0
