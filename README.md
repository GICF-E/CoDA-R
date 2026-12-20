# CoDA-R · Coupled Dual-Adversarial Regularized Self-Play

[中文](README_zh.md) · [Paper](ICML/main.pdf) · [Chinese manuscript](ICML/main_zh.pdf) · [Experimental protocol](docs/protocol.md) · [Palm Duel](https://github.com/GICF-E/Sirius-transformer)

CoDA-R is a regularized self-play algorithm for two-player zero-sum games. A single policy network trains against itself and an open pool of opponents. CoDA-R assigns training weights according to each opponent’s payoff advantage over the current policy.

This repository contains numerical tests in finite matrix games, neural experiments in five imperfect-information games, and analysis scripts. The current protocol revises the experiments reported in the bundled manuscript.

## Neural experiments

### Main comparisons

We evaluate policies in Leduc poker, Goofspiel(4), and one-die Liar’s Dice with four million games per run and ten evaluation seeds per setting. The primary metric is mean exploitability over the final 20% of the game budget (`tail_mean`). We also report the worst value in that interval, the final value, and paired differences across seeds.

| Experiment | Design and objective |
|---|---|
| `main` · Equal game budgets | Compare CoDA-R with PPO self-play, R-NaD-PPO, MMD-PPO, EMAgnet-PPO, Uniform FSP, PFSP, PSRO, and NFSP under a common game budget. We report single-network policies and mixtures separately. |
| `diag-tail` · Late-training degradation | Vary entropy and learning rate schedules in R-NaD-PPO and CoDA-R to measure their effects on late increases in exploitability. |
| `ablations` · Component studies | Vary individual components of CoDA-R under matched training conditions to measure their effects on policy quality and detection delay. |

The no-oracle control uses self-play with CoDA-R’s tuned settings and an empty opponent pool. Exact best-response controls measure the effect of oracle strength and require additional computation.

<details>
<summary>Ablations A1–A11</summary>

| ID | Experiment | Objective |
|---|---|---|
| A1 | Fixed and moving anchors | Measure the influence of past weights on current opponent selection. |
| A2 | Sampling distribution | Compare training performance across sampling distributions. |
| A3 | Active probing | Measure how probe timing, probe budget, and the weight of prior estimates affect detection delays and missed events. |
| A4 | Exact loss rates | Quantify the performance cost of estimating loss rates from samples. |
| A5 | Opponent generation | Assess the effects of best-response strength and training cost on policy quality. |
| A6 | Mirror refresh | Measure sensitivity to the update frequency of the self-play opponent. |
| A7 | Frozen opponent weights | Isolate the effect of updating opponent weights during training. |
| A8 | Proximal regularization | Compare policy quality across forms of regularization. |
| A9 | Pool composition | Vary pool capacity and measure the effect of adding two or four historical snapshots. |
| A10 | Weight normalization | Separate the effects of relative opponent weights and total training weight. |
| A11 | Matched PFSP | Compare CoDA-R and PFSP under identical training settings apart from the selection rule. |

</details>

### Mechanism studies

We conduct four controlled studies in Leduc poker and Goofspiel(4) with six seeds per setting.

| ID | Experiment | Design and objective |
|---|---|---|
| M1 | `vuln-repair` · Recurring vulnerabilities | Restore an earlier policy after the learner has neutralized a designated attacker. Measure the delay before the attacker regains weight, the time to repair, and the repair rate. |
| M2 | `open-pool` · Pool expansion | Vary pool size across 4, 16, and 64 members. Measure the training weight allocated to weak and duplicate opponents and its effect on exploitability. |
| M3 | `hidden-hole` · Hidden vulnerabilities | Introduce weaknesses at information sets with different opponent reach probabilities to compare repair rates in rarely visited situations. |
| M4 | `forgetting` · Policy retention | Continue training from a common near-equilibrium policy. Measure changes in exploitability, policy drift across information sets, and loss rates against earlier policies. |

### Larger games

We compare seven methods in 3×3 Abrupt Dark Hex and Abrupt Phantom Tic-Tac-Toe with five seeds per setting.

| Experiment | Design and objective |
|---|---|
| `scale-train` · Transfer | Train with hyperparameters selected on Goofspiel(4) to evaluate transfer to larger games. |
| `scale-eval` · Full-tree evaluation | Compute exact exploitability at saved checkpoints to compare learning curves and late-training performance. |
| `scale-crossplay` · Round robin | Evaluate all pairs of final policies to measure head-to-head performance across methods. |
| `scale-history` · Historical opponents | Evaluate pairs of policies from the same run to quantify forgetting. |

## Finite matrix games

The matrix-game experiments test theoretical predictions for exact and approximate updates. Known payoffs also allow direct comparisons of sampling and opponent selection rules.

| ID | Experiment | Objective |
|---|---|---|
| T1 | `theory-energy` | Verify the one-step energy inequality and its cumulative bound. |
| T2 | `theory-pool-changes` | Test the energy bound under opponent admission and eviction. |
| T3 | `theory-certificates` | Verify exploitability bounds for the current policy, the pool, and two mixtures. |
| T4 | `theory-convergence` | Compare best-iterate and last-iterate convergence rates. |
| T5 | `theory-inexact` | Check energy and exploitability bounds under estimation and solver errors. |
| T6 | `theory-necessity` | Test the roles of the mirror update, self-play share, and paired opponent weights. |
| T7 | `theory-anchor-witness` | Compare fixed and moving anchors at constructed non-Nash fixed points. |
| T8 | `theory-anchor-basin` | Estimate how often moving anchors converge to non-Nash fixed points from random starts. |
| T9 | `theory-sampling` | Compare estimation error, effective sample size, and exploitability under finite sampling. |
| T10 | `theory-pool-rules` | Measure weight assigned to tied opponents and response delays when opponents regain an advantage. |
| T11 | `theory-oracle-rate` | Measure the effect of adding exact or approximate best responses on convergence rates. |
| T12 | `theory-adversarial-pool` | Evaluate robustness to adversarially constructed opponent pools. |

## Pilot studies · Selecting the training harness

We ran three short studies in Leduc poker and Goofspiel(4) to select a training harness for CoDA-R. The formal neural experiments use this harness as the starting point for method-specific tuning. We reserved seeds 910–912 for development and excluded pilot results from the formal evaluation.

| Experiment | Objective |
|---|---|
| P1 · Stability near equilibrium | Evaluate the sensitivity of policy stability to PPO settings from a common near-equilibrium policy. |
| P2 · Random initialization | Compare early learning across self-play methods and regularization schedules. |
| P3 · Opponent pools | Compare probing, loss estimation, and opponent generation schemes. Test how retaining historical snapshots interacts with the probe budget. |

Formal CoDA-R uses P3 arm A (`no snapshots`). It keeps historical learner snapshots out of the opponent pool and spends 64 games per rollout on seat-swapped probes when the pool is nonempty. The original reference arm, `P3 full`, retains two snapshots.

[Code](experiment/experiments/pilot.py) · [Report](results/pilot/summary.md) · [Per-seed metrics](results/pilot/records.json) · [Complete data and model weights](results/pilot/pilot.zip)

## Formal tuning and reference curves

Tuning and formal evaluation use disjoint seeds.

| Experiment | Objective |
|---|---|
| `tune-a` · Baseline tuning | Select hyperparameters for the four PPO self-play methods, PSRO, and NFSP. |
| `tune-b` · Pool methods | Select hyperparameters for Uniform FSP, PFSP, and CoDA-R. |
| `references` · Reference curves | Compute tabular CFR+ exploitability curves in the three main games. |

## Reproduction

### Environment

```powershell
conda create -n coda-r python=3.11
conda activate coda-r
pip install -r requirements.txt
```

`preflight` checks the game environments, training entry points, and evaluator consistency. `feasibility` estimates runtime and memory requirements per game. Formal preflight and exact evaluation of the larger games require [exp-a-spiel](https://github.com/gabrfarina/exp-a-spiel).

Training runs on the CPU. `scale-eval` uses CUDA for batched policy inference when available and falls back to the CPU if GPU memory is insufficient. Full-tree traversal runs on the CPU, one evaluator at a time, and requires approximately 30 GB of system memory even for smoke tests.

<details>
<summary>Building exp-a-spiel on Windows</summary>

The bundled [exp-a-spiel source](third_party/exp-a-spiel/) includes MSVC compatibility patches. The build requires Visual Studio Build Tools with the Desktop development with C++ workload.

```powershell
conda install -c conda-forge --no-deps "libboost-headers>=1.85"
pip install "cmake>=3.29" ninja pybind11 scikit-build-core
$env:CMAKE_GENERATOR = "Ninja"
$env:CMAKE_PREFIX_PATH = "$env:CONDA_PREFIX\Library"
cmd /c "call ""<VS install dir>\VC\Auxiliary\Build\vcvars64.bat"" && python -m pip install --no-build-isolation .\third_party\exp-a-spiel"
```

</details>

### Commands

| Experiment group | Command |
|---|---|
| Reproduce pilot studies P1–P3 separately | `python -m experiment pilot --workers 24 --resume` |
| Formal experiments, including checks, tuning, T9, and large-game evaluation | `python -m experiment formal --workers 24 --resume` |
| All matrix-game experiments T1–T12 | `python -m experiment theory --workers 24 --resume` |
| Experiment registry and dependencies | `python -m experiment --list` |
| Saved pilot progress and estimated time remaining | `python -m experiment pilot --status --workers 24` |
| Tables and figures | `python -m analysis` |

`formal` uses the selected training harness directly. Running the pilot is optional. To rebuild the pilot tables from the published data, extract `results/pilot/pilot.zip` into an empty directory and run `python -m experiment pilot --output-root <extraction-directory> --resume`.

`--workers` sets the number of parallel processes. The terminal displays progress and estimated time remaining for the current experiment, each stage, and active jobs. `--no-progress` enables plain logs.

`--resume` reuses completed jobs by name and configuration and runs new, interrupted, or failed jobs. Omitting it resets the experiment ledger. Resume skips source and dependency version checks. Use separate `--output-root` directories to compare implementations under identical settings.

### Outputs

- `experiment/outputs-v2/<experiment>/summary.md` contains the experiment report. `cells.jsonl` records job status.
- `analysis/outputs-v2/` contains tables and figures. With the default paths, analysis can also read retained T1–T8 and T10–T12 results from `experiment/outputs/` when the corresponding new directory is absent. For a custom data directory, pass the same `--output-root` to both commands.
- `--smoke` runs a reduced-budget workflow check and writes to `.tmp/experiment-smoke-v2/`.

### Tests

```powershell
python -m pyright experiment analysis
python -m pytest experiment/tests analysis/tests -q -p no:cacheprovider
```
