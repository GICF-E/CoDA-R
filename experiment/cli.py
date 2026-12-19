"""命令行入口：查看计划、运行实验或分组、查询进度。"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch

from experiment.common.io_util import OUTPUT_ROOT, SMOKE_ROOT, load_json, log
from experiment.common.progress import Progress
from experiment.common.runner import RunOptions, cell_status, latest_records, protocol_id
from experiment.experiments import pilot
from experiment.registry import BY_ID, EXPERIMENTS, GROUPS, expand


def _print_plan() -> None:
    for e in EXPERIMENTS:
        count = f"{e.planned()} cells" if e.planned is not None else ""
        needs = f"needs {', '.join(e.needs)}" if e.needs else ""
        print(f"{e.id:24} {e.group:11} {count:>12}  {e.title}  {needs}")
    print("groups: " + ", ".join(f"{name} ({len(ids)})" for name, ids in GROUPS.items()))


def _print_status(root: Path) -> None:
    for e in EXPERIMENTS:
        state = cell_status(root / e.id)
        planned = e.planned() if e.planned is not None else None
        detail = f"{state['done']}/{planned if planned is not None else '?'} done, {state['error']} failed" \
            if state["exists"] else "not started"
        print(f"{e.id:24} {detail}")


def main() -> None:
    parser = argparse.ArgumentParser(description = "CoDA-R experiments")
    parser.add_argument("exp", nargs = "?", help = "experiment id or group (see --list)")
    parser.add_argument("--list", action = "store_true", help = "show the plan and cell counts")
    parser.add_argument("--status", action = "store_true", help = "show progress under the output root")
    parser.add_argument("--smoke", action = "store_true", help = "tiny budgets; output goes to .tmp/experiment-smoke-v2")
    parser.add_argument("--resume", action = "store_true", help = "skip finished cells; without it the experiment starts over")
    parser.add_argument("--workers", type = int, default = 1, help = "parallel worker processes")
    parser.add_argument("--no-progress", action = "store_true", help = "use simple per-cell logs instead of progress bars")
    parser.add_argument("--max-cells", type = int, default = None, help = "run at most this many cells, then stop")
    parser.add_argument("--output-root", type = Path, default = None, help = "root directory; each experiment uses <root>/<id>")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    root = args.output_root or (SMOKE_ROOT if args.smoke else OUTPUT_ROOT)
    if args.status:
        if args.exp == "pilot":
            out = root / "pilot"
            manifest = out / "protocol.json"
            if (out / "cells.jsonl").exists() and (
                    not manifest.exists() or load_json(manifest) != dict(protocol = protocol_id(), smoke = args.smoke)):
                parser.error(f"{out}: incompatible experiment version or smoke flag")
            bases, cells = pilot.specs(args.smoke)
            progress = Progress("pilot", args.workers)
            records = latest_records(out)
            progress.plan(bases + cells, records, snapshot = True)
            print(f"Saved results only. ETA assumes {args.workers} worker(s) on resume.")
            for line in progress.lines(110, 32, snapshot = True):
                print(line)
            return
        _print_status(root)
        return
    if args.list or args.exp is None:
        _print_plan()
        return
    try:
        ids = expand(args.exp)
    except ValueError as exc:
        parser.error(str(exc))
    for i, exp_id in enumerate(ids, start = 1):
        log(f"({i}/{len(ids)}) {exp_id}: {BY_ID[exp_id].title}" + (" [smoke]" if args.smoke else ""))
        display = nullcontext(None) if args.no_progress else Progress(
            exp_id, args.workers, group = (i, len(ids)), limited = args.max_cells is not None)
        with display as progress:
            options = RunOptions(out = root / exp_id, smoke = args.smoke, resume = args.resume, max_cells = args.max_cells,
                                 workers = args.workers, progress = progress)
            out = BY_ID[exp_id].run(options)
        if cell_status(out)["error"]:
            raise RuntimeError(f"{exp_id} has failed cells. Inspect cells.jsonl and retry with --resume.")
        log(f"finished {exp_id} -> {out}")


if __name__ == "__main__":
    main()
