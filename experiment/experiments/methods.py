"""Formal method presets. All tuned methods receive 15 candidates per game."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any

from experiment.neural.config import RunConfig

ENT_FINALS = (0.01, 0.03, 0.05, 0.1, 0.2)
# Utility range / RMS utility for independently uniform legal actions, pooled over seats.
# Exact tree enumeration on small games. Scale transfer keeps the source game's c.
C_SCALE = {"kuhn_poker": 2.743977362280141, "leduc_poker": 5.760469037166026,
           "goofspiel4": 2.2283440581246223, "liars_dice": 2.0}
CODA_C = (1.5, 3.0, 7.5)


@dataclass(frozen = True)
class Method:
    name: str
    title: str
    # single = 部署 latest 单网络；mixture = 部署多网络混合或平均网络
    deployment: str
    base: dict[str, Any] = field(default_factory = dict)
    # 与熵终值组合的方法特有参数；None 表示不调参（由别的方法的选择派生）
    param: str | None = None
    values: tuple[float, ...] = ()


_POOL = dict(proximal = "shaping", oracle = "ppo")
METHODS: dict[str, Method] = {m.name: m for m in (
    Method("selfplay", "PPO self-play", "single", dict(proximal = "none"), "lr", (5e-5, 1e-4, 3e-4)),
    Method("rnad", "R-NaD-PPO", "single", dict(proximal = "shaping"), "eta", (0.05, 0.1, 0.2)),
    Method("mmd", "MMD-PPO", "single", dict(proximal = "mmd"), "eta", (0.05, 0.1, 0.2)),
    Method("emag", "EMAgnet-PPO", "single", dict(proximal = "ema"), "eta", (0.05, 0.1, 0.2)),
    Method("ufsp", "Uniform FSP", "single", dict(rule = "uniform", snapshots_keep = 2, **_POOL), "self_share", (0.5, 0.8, 0.9)),
    Method("pfsp", "PFSP", "single", dict(rule = "pfsp", snapshots_keep = 2, **_POOL), "pfsp_exponent", (1.0, 2.0, 3.0)),
    Method("coda_r", "CoDA-R", "single", dict(rule = "coda_r", **_POOL), "coda_c"),
    Method("psro", "PSRO (PPO BR)", "mixture", dict(algorithm = "psro", oracle = "ppo"), "oracle_rollouts", (10, 20, 40)),
    Method("nfsp", "NFSP", "mixture", dict(algorithm = "nfsp"), "nfsp_anticipatory", (0.05, 0.1, 0.2)),
)}
PSRO_ENT = (0.001, 0.003, 0.01, 0.02, 0.05)
NFSP_LRS = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)

# 两阶段调参：B 阶段的方法要用 A 阶段 R-NaD-PPO 选出的 eta
TUNE_STAGE_A = ("selfplay", "rnad", "mmd", "emag", "psro", "nfsp")
TUNE_STAGE_B = ("ufsp", "pfsp", "coda_r")
INHERITS_ETA = frozenset(TUNE_STAGE_B)

# 主实验额外的派生方法：沿用来源方法的选择，只改 oracle
DERIVED: dict[str, tuple[str, dict[str, Any], str, str]] = {
    "coda_r_no_oracle": ("coda_r", dict(oracle = "none"), "CoDA-R no oracle", "single"),
    "coda_r_exact_br": ("coda_r", dict(oracle = "exact_br"), "CoDA-R exact-BR oracle (upper bound)", "single"),
    "pfsp_exact_br": ("pfsp", dict(oracle = "exact_br"), "PFSP exact-BR oracle (upper bound)", "single"),
    "psro_exact_br": ("psro", dict(oracle = "exact_br"), "PSRO exact BR (upper bound)", "mixture"),
}
# 混合输出 q / Q 只对 CoDA-R 有定义
MIXTURE_METHODS = frozenset({"coda_r", "coda_r_no_oracle", "coda_r_exact_br"})


def grid(method: str, env: str) -> list[dict[str, Any]]:
    """一种方法在一个游戏上的 15 个调参配置。"""
    spec = METHODS[method]
    if method == "nfsp":
        return [dict(nfsp_anticipatory = a, nfsp_lr = lr) for a, lr in product(spec.values, NFSP_LRS)]
    values = CODA_C if method == "coda_r" else spec.values
    assert spec.param is not None
    if method == "psro":
        return [{"oracle_ent_final": ent, spec.param: value}
                for ent, value in product(PSRO_ENT, values)]
    return [{"ent_final": ent, spec.param: value} for ent, value in product(ENT_FINALS, values)]


def params_label(params: dict[str, Any]) -> str:
    return ",".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in sorted(params.items()))


def build_config(method: str, env: str, seed: int, budget: int, params: dict[str, Any], label: str | None = None,
                 **extra: Any) -> RunConfig:
    """来源方法的基本设定 + 选出（或待试）的参数 + 实验额外覆盖。"""
    if method in DERIVED:
        source, overrides, title, _deployment = DERIVED[method]
        base = {**METHODS[source].base, **overrides}
    else:
        title = METHODS[method].title
        base = dict(METHODS[method].base)
    if method in MIXTURE_METHODS:
        base["evaluate_mixtures"] = True
    opts = {**base, **params, **extra}
    if "coda_c" in opts:
        opts["coda_c"] *= C_SCALE.get(env, C_SCALE["goofspiel4"])
    return RunConfig(env = env, label = label or title, seed = seed, budget = budget, **opts)


def title(method: str) -> str:
    return DERIVED[method][2] if method in DERIVED else METHODS[method].title


def deployment(method: str) -> str:
    return DERIVED[method][3] if method in DERIVED else METHODS[method].deployment


def source_method(method: str) -> str:
    return DERIVED[method][0] if method in DERIVED else method
