"""One independent grid for the three development studies. Never reads selected.json."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiment.common.runner import CellSpec, RunOptions, latest_records, prepare_output, require_complete, run_cells
from experiment.experiments.cells import train_spec
from experiment.experiments.mechanisms import DISTILL_STEPS, HOLE_CFR_ITERATIONS, _cfr_table, _distilled
from experiment.experiments.methods import build_config
from experiment.experiments.protocol import ABLATION_GAMES, DEV_SEEDS, MAIN_BUDGET, PROBE_CONTROLS
from experiment.experiments.report import CellResult, Pair, diagnostics, group, load_results, write_grid_report
from experiment.neural.config import config_from_dict
from experiment.neural.envs import load_game
from experiment.neural.train import TrainHooks, run_training

# Rollouts from the common distilled start, then two groups of random-start prefixes.
SHORT = 64 * 512
PREFIX = 512 * 512
STABILITY: dict[str, dict[str, Any]] = {
    "full": {},
    "unit variance": dict(adv_floor = 0.0),
    "floor 0.25": dict(adv_floor = 0.25),
    "low entropy": dict(ent_start = 0.003, ent_final = 0.003),
    "constant lr": dict(lr_final_frac = 1.0),
    "high lr": dict(lr = 3e-4),
    "one epoch": dict(epochs = 1),
    "four epochs": dict(epochs = 4),
    "no KL stop": dict(target_kl = 0.0),
    "one seat": dict(both_seats = False),
    "legacy settings": dict(adv_floor = 0.0, ent_start = 0.003, ent_final = 0.003, lr = 3e-4,
                            lr_final_frac = 1.0, epochs = 4, target_kl = 0.0, both_seats = False),
}
BASELINES: dict[str, tuple[str, dict[str, Any]]] = {
    **{name: (name, {}) for name in ("selfplay", "rnad", "mmd", "emag", "ufsp", "pfsp")},
    "outer KL": ("rnad", dict(proximal = "kl")),
    "inverse sqrt lr": ("rnad", dict(lr_power = 0.5)),
    **{f"constant entropy {x}": ("rnad", dict(ent_start = x, ent_final = x)) for x in (0.01, 0.05, 0.1, 0.2)},
}
COMBINED = "no snapshots + probes 16"
POOL: dict[str, dict[str, Any]] = {
    "full": {}, "post probes": dict(detection = "post"), "no probes": dict(detection = "none"),
    "exact losses": dict(loss_estimator = "exact"), "no oracle": dict(oracle = "none"),
    "long BR": dict(oracle_rollouts = 20), "short BR": dict(oracle_rollouts = 5),
    "capacity 16": dict(pool_capacity = 16), "no snapshots": dict(snapshots_keep = 0),
    "normalized field": dict(normalize_field = True),
    **{f"kappa {x}": dict(kappa = float(x)) for x in (8, 32, 64)},
    **{f"probes {x}": dict(probe_games = x) for x in PROBE_CONTROLS},
    **{f"c {x}": dict(coda_c = x) for x in (1.5, 7.5)},
    COMBINED: dict(snapshots_keep = 0, probe_games = 16),
}


def _prepare(payload: dict[str, Any], cell_dir: Path) -> dict[str, Any]:
    game = load_game(payload["env"])
    table = _cfr_table(game, payload["iterations"])
    net, fit = _distilled(game, table, payload["seed"], payload["hidden"], payload["steps"])
    torch.save(net.state_dict(), cell_dir / "base.pt")
    return fit


def specs(smoke: bool) -> tuple[list[CellSpec], list[CellSpec]]:
    bases, cells = [], []
    for env in ABLATION_GAMES:
        for seed in DEV_SEEDS[:1] if smoke else DEV_SEEDS:
            base = CellSpec(f"{env}_pilot-base_s{seed}", dict(env = env, seed = seed, role = "prep",
                            hidden = 8 if smoke else 128, iterations = 4 if smoke else HOLE_CFR_ITERATIONS,
                            steps = 20 if smoke else DISTILL_STEPS))
            bases.append(base)
            for phase, variants in enumerate(({k: ("rnad", v) for k, v in STABILITY.items()},
                                               BASELINES, {k: ("coda_r", v) for k, v in POOL.items()}), 1):
                for name, (method, changes) in variants.items():
                    # Preserve the original development grid and its saved IDs. P3 A is the formal setting.
                    opts: dict[str, Any] = dict(evaluate_mixtures = False, gradient_diagnostics = True, snapshots_keep = 2)
                    if phase == 1:
                        opts.update(ent_start = 0.05, tail_eval_rollouts = 1)
                    else:
                        opts.update(schedule_budget = MAIN_BUDGET, exact_loss_every = 8)
                    if phase == 3:
                        opts.update(coda_c = 3.0)
                    cfg = build_config(method, env, seed, SHORT if phase == 1 else PREFIX, {},
                                       label = f"P{phase} {name}", **{**opts, **changes})
                    cells.append(train_spec(cfg, smoke, phase = phase, method = method, variant = name,
                                            prep = base.cell_id if phase == 1 else None, deployment = "single"))
    return bases, cells


def _run(payload: dict[str, Any], cell_dir: Path) -> dict[str, Any]:
    hooks = TrainHooks()
    if payload["prep"]:
        hooks.initial_state = torch.load(cell_dir.parent / payload["prep"] / "base.pt", map_location = "cpu")
    return run_training(config_from_dict(payload["config"]), cell_dir, hooks)


def _snapshot_probe_lines(results: list[CellResult]) -> list[str]:
    """只比较同一游戏、同一种子下齐全的四组，同时报告空池期等因素带来的预算变化。"""
    labels = ("P3 full", "P3 no snapshots", "P3 probes 16", f"P3 {COMBINED}")
    lines = ["## P3 历史快照与探测预算", "",
             "P3 的原参照组（full）保留两个历史快照，每批探测 64 局。A 取消快照，B 将探测减至 16 局，C 同时应用两项改动。",
             "四组均固定 κ=16。只列出四组齐全的种子。正式 CoDA-R 采用 A 组（no snapshots）。",
             "前四个数值为末段平均 Expl。交互差为 (C − B) − (A − full)，负值表示减少探测后取消快照更有利。",
             "最后两列依次给出 A 相对 full、C 相对 B 的实际局数变化。空池时跳过探测。", "",
             "|游戏|种子|full|A|B|C|交互差|节省探测局数|增加训练局数|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (env, seed), runs in sorted(group(results, lambda r: (r.cfg.env, r.cfg.seed)).items()):
        by_label = {r.cfg.label: r for r in runs}
        if not all(label in by_label for label in labels):
            continue
        arms = [by_label[label] for label in labels]
        base, a, b, c = [r.metrics()["tail_mean"] for r in arms]
        probes = [r.summary["breakdown"].get("probe", 0) for r in arms]
        learner = [r.summary["learner_games"] for r in arms]
        lines.append(f"|{env}|{seed}|{base:.4g}|{a:.4g}|{b:.4g}|{c:.4g}|{(c-b)-(a-base):+.4g}|"
                     f"{probes[0]-probes[1]} / {probes[2]-probes[3]}|"
                     f"{learner[1]-learner[0]} / {learner[3]-learner[2]}|")
    return lines + [""]


def run_pilot(options: RunOptions) -> Path:
    out = prepare_output(options)
    bases, cells = specs(options.smoke)
    if options.progress:
        options.progress.plan(bases + cells, latest_records(out))
    initial = run_cells(bases, _prepare, options)
    # No training arm consumes another arm's results. Only P1 shares initial weights.
    ready = [c for c in cells if not c.payload["prep"] or initial.get(c.payload["prep"], {}).get("status") == "done"]
    records = run_cells(ready, _run, options)
    results = load_results(out, records)
    notes = ["本组开发实验用于选择正式 CoDA-R 实验的训练配置。P1 从相同 CFR+ 蒸馏起点出发，P2 和 P3 从随机初始化出发。",
             "P2 和 P3 共用四百万局日程的前缀，末段指前缀的最后 20%。开发种子不参加正式统计。"]
    lines = _snapshot_probe_lines(results)
    lines += ["## 训练诊断", "", "|Game|Arm|Δ expl at end|adv std|floor hit|update KL|clip|grad cosine|probe share|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for (env, name), runs in sorted(group(results).items()):
        hist = [row for run in runs for row in run.history if "adv_std" in row]
        if not hist:
            continue
        delta = np.mean([r.series("exploitability")[-1][1] - r.series("exploitability")[0][1] for r in runs])
        hit = np.mean([h["adv_std"] < runs[0].cfg.adv_floor for h in hist])
        values = [np.mean([h[k] for h in hist]) for k in ("adv_std", "update_kl", "clip_fraction", "grad_cos")]
        share = np.mean([diagnostics(r)["probe_share"] for r in runs])
        lines.append(f"|{env}|{name}|{delta:.4g}|{values[0]:.3g}|{hit:.1%}|{values[1]:.3g}|"
                     f"{values[2]:.3g}|{values[3]:.3g}|{share:.1%}|")
    pairs = [Pair(f"P1 {v}", "P1 full") for v in STABILITY if v != "full"]
    pairs += [Pair(f"P3 {v}", "P3 full") for v in POOL if v != "full"]
    pairs += [Pair(f"P3 {COMBINED}", f"P3 {v}") for v in ("no snapshots", "probes 16")]
    pairs += [Pair("P3 full", "P2 " + v) for v in BASELINES]
    write_grid_report(out, "Pilot · P1 / P2 / P3", notes, results, len(cells), pairs, lines, plots = False)
    if options.max_cells is None:
        require_complete(bases + cells, {**initial, **records})
    return out


def planned_cells() -> int:
    return sum(map(len, specs(False)))
