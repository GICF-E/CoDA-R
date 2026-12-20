"""Progress is observational. Never change resume decisions or the game budget."""
from __future__ import annotations

from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiment.common.progress import Job, Progress, advance, counting, duration, forecast
from experiment.common.runner import CellSpec, RunOptions, _parallel_order, latest_records, prepare_output, run_cells
from experiment.experiments import pilot
from experiment.neural.budget import count_game, current_ledger, game_kind, measured_run


def _spec(phase: int, seed: int = 910) -> CellSpec:
    return CellSpec(f"job-{phase}-{seed}", dict(phase = phase, config = dict(
        seed = seed, env = "leduc_poker", budget = 100, label = f"P{phase} full")))


def test_progress_resumes_all_pilot_phases_before_prep():
    bases, cells = pilot.specs(False)
    p = Progress("pilot", 24, StringIO())
    history = {j.cell_id: dict(status = "done", elapsed_s = 100) for j in bases + cells[:1]}
    p.plan(bases + cells, history)
    p.plan(bases, history)
    p.start(cells[1].cell_id, SimpleNamespace(value = 16384))
    rows = p.lines(105, 32)
    assert "7/252" in rows[1] and "3.0%" in rows[1]
    assert "6/6" in rows[2] and "1/66" in rows[3] and "0/72" in rows[4] and "0/108" in rows[5]
    assert "16384/32768 games" in rows[-1] and "P1 unit variance" in rows[-1]
    assert "finish ~" in rows[0] and "--:--:--" not in rows[1]


def test_long_baselines_start_early_and_eta_uses_algorithm_rates():
    def spec(method: str, game: str, seed: int):
        return CellSpec(f"{method}-{game}-{seed}", dict(config = dict(
            env = game, algorithm = method, seed = seed, budget = 100)))

    jobs = [spec("ppo", "L", 0), spec("nfsp", "L", 1), spec("nfsp", "L", 2), spec("nfsp", "G", 1)]
    assert _parallel_order(jobs) == [jobs[i] for i in (1, 3, 2, 0)]
    done = [Job("Train", "ppo", "L", "games", 100, "done", elapsed = 1, algorithm = "ppo"),
            Job("Train", "nfsp", "L", "games", 100, "done", elapsed = 6, algorithm = "nfsp")]
    assert forecast(done + [Job.from_spec(jobs[2])], 1, 100) == {"Train": 6}


def test_forecast_respects_barrier_and_shared_queue():
    jobs = [
        Job("Prep", "base", "", "steps", 10, "done", elapsed = 5),
        Job("Prep", "base2", "", "steps", 10),
        Job("P1", "old", "L", "games", 100, "done", elapsed = 10),
        Job("P1", "a", "L", "games", 100),
        Job("P2", "b", "L", "games", 200),
        Job("P3", "c", "L", "games", 100),
    ]
    assert forecast(jobs, 2, 100) == {"Prep": 5, "P1": 15, "P2": 25, "P3": 25}
    jobs[1].state = "done"
    jobs[3].state, jobs[3].counter, jobs[3].started = "running", SimpleNamespace(value = 50), 95
    assert forecast(jobs, 2, 100) == {"Prep": 0, "P1": 5, "P2": 20, "P3": 15}
    assert duration(90061) == "25:01:01" and duration(None) == "--:--:--"


def test_progress_retries_reset_and_failures_stay_incomplete():
    stream = StringIO()
    p = Progress("pilot", 1, stream)
    spec = _spec(3)
    p.plan([spec], {})
    p.start(spec.cell_id, SimpleNamespace(value = 100))
    assert "99.9%" in p.lines(110, 24)[1]
    p.start(spec.cell_id, SimpleNamespace(value = 0))
    assert "0/100 games" in p.lines(110, 24)[-1]
    p.finish(spec.cell_id, dict(status = "error"))
    p.draw()
    assert "1 failed" in stream.getvalue() and "0/1 ETA --:--:--" in stream.getvalue()
    assert "\033" not in stream.getvalue()


def test_windows_terminal_with_generic_term(monkeypatch):
    import os
    if os.name != "nt":
        pytest.skip("Windows console detection")
    monkeypatch.setenv("TERM", "dumb")
    stream = StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: True)
    assert Progress("pilot", 24, stream).tty
    assert not Progress("pilot", 24, StringIO()).tty


def test_tty_24_workers_page_repaint_and_resize():
    stream = StringIO()
    p = Progress("pilot", 24, stream)
    p.tty = True
    specs = [_spec(3, seed) for seed in range(24)]
    p.plan(specs, {})
    for spec in specs:
        p.start(spec.cell_id, SimpleNamespace(value = 15))
    rows = p.lines(79, 16)
    assert any("rotating" in row for row in rows) and len(rows) < 16
    assert all(len(row) <= 79 for row in rows)
    assert "ETA " in rows[-1] and "15/100 games" in rows[-1]
    assert len(p.lines(100, 32)) == 26
    p.draw()
    p.finish(specs[0].cell_id, dict(status = "done"))
    p.draw()
    assert "\033[J" in stream.getvalue()


def test_ledger_counter_excludes_diagnostics_and_restores_on_exception():
    @measured_run
    def play():
        count_game()
        with game_kind("probe"):
            count_game()
        with game_kind("diagnostic"):
            count_game()
        assert current_ledger().algorithmic_total == 2 and current_ledger().total == 3

    counter = SimpleNamespace(value = 0)
    with pytest.raises(ValueError), counting(counter):
        play()
        raise ValueError
    advance()
    assert counter.value == 2


def _work(payload: dict, cell_dir: Path) -> dict:
    print("training output")
    advance(100)
    return dict(ok = True)


def test_serial_progress_resume_skips_done_and_keeps_logs(tmp_path: Path):
    stream = StringIO()
    specs = [_spec(1), _spec(2)]
    for resume in (False, True):
        with Progress("pilot", 1, stream) as p:
            options = RunOptions(tmp_path, resume = resume, max_cells = 1, progress = p)
            prepare_output(options)
            run_cells(specs, _work, options)
    assert len(latest_records(tmp_path)) == 2
    assert "training output" in (tmp_path / specs[0].cell_id / "log.txt").read_text(encoding = "utf-8")
    assert "2/2 ETA 00:00:00" in stream.getvalue()
    assert "training output" not in stream.getvalue()
