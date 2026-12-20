# CoDA-R · Coupled Dual-Adversarial Regularized Self-Play

[English](README.md) · [论文](ICML/main.pdf) · [中文稿](ICML/main_zh.pdf) · [实验协议](docs/protocol_zh.md) · [Palm Duel](https://github.com/GICF-E/Sirius-transformer)

CoDA-R 是面向双人零和博弈的正则化自博弈算法。训练过程中，单个策略网络同时与自身和开放对手池对弈。算法根据各对手相对于当前策略的收益优势分配训练权重。

本仓库包含有限矩阵博弈中的理论检验、五个不完全信息博弈上的神经网络实验及配套分析代码。当前实验协议已更新，仓库内的论文稿仍报告前一版实验结果。

## 神经网络实验

### 主要对比

主实验覆盖 Leduc Poker、Goofspiel(4) 和单骰 Liar’s Dice。每次训练使用 400 万局对局预算，每组运行 10 个评估种子。主要指标为最后 20% 预算内的平均可利用度（`tail_mean`），同时报告该区间的最差值、预算终点值及跨种子的配对差异。

| 实验 | 设计与目的 |
|---|---|
| `main` 同预算比较 | 将 CoDA-R 与 PPO 自博弈、R-NaD-PPO、MMD-PPO、EMAgnet-PPO、Uniform FSP、PFSP、PSRO 和 NFSP 比较，评估相同对局预算下的策略质量。单网络和混合策略分表报告。 |
| `diag-tail` 训练末段退化 | 在 R-NaD-PPO 和 CoDA-R 上改变熵系数与学习率日程，量化两者对可利用度回升的影响。 |
| `ablations` 组件消融 | 在相同训练配置下逐项修改 CoDA-R，估计各组件对策略质量和漏洞发现延迟的贡献。 |

无 oracle 对照沿用 CoDA-R 选出的训练参数，始终在空池下自博弈。精确最佳应对（exact BR）对照用于评估对手生成强度的影响，需要额外计算，单独列示。

<details>
<summary>消融实验 A1–A11</summary>

| 编号 | 实验 | 目的 |
|---|---|---|
| A1 | 固定锚与移动锚 | 评估历史权重对当前对手分配的影响。 |
| A2 | 采样分布 | 比较不同采样分配下的训练表现。 |
| A3 | 主动探测 | 评估探测时机、预算及历史估计权重对发现延迟和漏检率的影响。 |
| A4 | 精确败率 | 量化采样估计误差造成的性能损失。 |
| A5 | 对手生成 | 评估最佳应对的强度和训练成本对最终策略的影响。 |
| A6 | 镜像策略刷新 | 分析自博弈对手更新频率的影响。 |
| A7 | 冻结对手权重 | 评估及时调整训练权重的贡献。 |
| A8 | 近端正则化 | 比较不同正则化形式下的策略质量。 |
| A9 | 对手池构成 | 评估池容量以及额外保留 2 或 4 个历史快照的影响。 |
| A10 | 训练权重归一化 | 区分相对权重分配与总权重变化的作用。 |
| A11 | 同配置 PFSP | 固定其余训练设置，直接比较 CoDA-R 与 PFSP 的对手选择规则。 |

</details>

### 机制实验

以下实验在 Leduc Poker 和 Goofspiel(4) 上进行，每组使用 6 个种子。

| 编号 | 实验 | 设计与目的 |
|---|---|---|
| M1 | `vuln-repair` 漏洞复现与修复 | 在指定攻击者受到压制后回退学习策略，使同一漏洞重新出现。比较各方法重新分配权重的延迟、修复时间和修复率。 |
| M2 | `open-pool` 开放对手池 | 将对手池扩展至 4、16 和 64 个成员，评估弱对手和重复成员占用的训练权重及其对可利用度的影响。 |
| M3 | `hidden-hole` 隐蔽漏洞 | 在不同对手到达概率的信息集上注入漏洞，比较各方法修复低频漏洞的能力。 |
| M4 | `forgetting` 策略遗忘 | 从相同的近均衡策略继续训练，测量可利用度变化、信息集上的策略漂移和对历史版本的败率。 |

### 规模实验

规模实验覆盖 3×3 Abrupt Dark Hex 和 Abrupt Phantom Tic-Tac-Toe，共比较 7 种方法，每组使用 5 个种子。

| 实验 | 设计与目的 |
|---|---|
| `scale-train` 跨游戏迁移 | 直接使用 Goofspiel(4) 上选定的超参数，评估训练配置在更大博弈中的适用性。 |
| `scale-eval` 全树评估 | 对训练过程中保存的策略计算精确可利用度，比较各方法的学习曲线和末段表现。 |
| `scale-crossplay` 循环赛 | 对所有最终策略进行两两对战，比较跨方法的平均得分。 |
| `scale-history` 历史策略对战 | 对同一次训练中的不同版本进行两两对战，测量策略遗忘。 |

## 有限矩阵博弈实验

矩阵博弈实验检验精确更新与近似更新的理论性质，并在可计算真实收益的环境中比较采样和对手选择规则。

| 编号 | 实验 | 目的 |
|---|---|---|
| T1 | `theory-energy` | 核验逐步能量不等式及其累积界。 |
| T2 | `theory-pool-changes` | 检验对手加入与淘汰对能量界的影响。 |
| T3 | `theory-certificates` | 核验当前策略、对手池及两种混合策略的可利用度上界。 |
| T4 | `theory-convergence` | 比较最佳迭代与末次迭代的收敛速率。 |
| T5 | `theory-inexact` | 检验存在求解和估计误差时的能量界与可利用度上界。 |
| T6 | `theory-necessity` | 检验镜像更新、自博弈份额和对手权重配对条件的必要性。 |
| T7 | `theory-anchor-witness` | 用构造的非纳什不动点比较固定锚与移动锚。 |
| T8 | `theory-anchor-basin` | 估计移动锚从随机初始策略收敛至非纳什不动点的频率。 |
| T9 | `theory-sampling` | 比较有限采样下的估计误差、有效样本量和策略可利用度。 |
| T10 | `theory-pool-rules` | 比较平局对手获得的权重及旧对手恢复优势后的响应延迟。 |
| T11 | `theory-oracle-rate` | 测量持续引入精确或近似最佳应对对收敛速度的影响。 |
| T12 | `theory-adversarial-pool` | 评估不同对手选择规则对恶意构造的对手池的鲁棒性。 |

## Pilot · 训练配置选择

我们在 Leduc Poker 和 Goofspiel(4) 上开展三组短程实验，从候选方案中选出适合 CoDA-R 的训练配置（training harness）。后续神经网络实验以这套配置为基础，再按方法调参。Pilot 使用独立的开发种子 910–912，结果仅用于配置选择，不计入正式评估。

| 实验 | 目的 |
|---|---|
| P1 近均衡稳定性 | 从共同的近均衡策略出发，评估 PPO 训练设置对策略稳定性的影响。 |
| P2 随机初始化 | 比较不同自博弈方法及正则化方案的早期学习表现。 |
| P3 对手池 | 比较探测、败率估计和对手生成方案，检验历史快照与探测预算的交互作用。 |

正式 CoDA-R 采用 P3 的 A 组（`no snapshots`）。对手池不保留主网络的历史快照，池非空时每批用 64 局换座探测。报告中的 `P3 full` 是保留两个快照的原始参照组。

[实验代码](experiment/experiments/pilot.py) · [结果报告](results/pilot/summary.md) · [逐种子指标](results/pilot/records.json) · [完整数据与模型权重](results/pilot/pilot.zip)

## 正式调参与参考曲线

调参与正式评估使用互不重叠的随机种子。

| 实验 | 目的 |
|---|---|
| `tune-a` 基线调参 | 为四种 PPO 自博弈方法、PSRO 和 NFSP 选择超参数。 |
| `tune-b` 对手池方法调参 | 为 Uniform FSP、PFSP 和 CoDA-R 选择超参数。 |
| `references` 参考曲线 | 在三个主实验博弈上计算表格 CFR+ 的可利用度曲线。 |

## 复现实验

### 环境

```powershell
conda create -n coda-r python=3.11
conda activate coda-r
pip install -r requirements.txt
```

`preflight` 检查游戏环境、训练入口和评估器的一致性，`feasibility` 估计各游戏的运行时间和内存需求。正式预检和规模实验的精确评估依赖 [exp-a-spiel](https://github.com/gabrfarina/exp-a-spiel)。

训练使用 CPU。`scale-eval` 在 CUDA 可用时自动用 GPU 批量计算策略，显存不足时回退到 CPU。全树遍历在 CPU 上单进程运行，峰值内存约 30 GB，冒烟测试也需要同等内存。

<details>
<summary>Windows 下的 exp-a-spiel 安装</summary>

依赖 Visual Studio Build Tools 的 C++ 桌面开发组件。仓库提供包含 MSVC 适配的 [exp-a-spiel 源码](third_party/exp-a-spiel/)。

```powershell
conda install -c conda-forge --no-deps "libboost-headers>=1.85"
pip install "cmake>=3.29" ninja pybind11 scikit-build-core
$env:CMAKE_GENERATOR = "Ninja"
$env:CMAKE_PREFIX_PATH = "$env:CONDA_PREFIX\Library"
cmd /c "call ""<VS 安装目录>\VC\Auxiliary\Build\vcvars64.bat"" && python -m pip install --no-build-isolation .\third_party\exp-a-spiel"
```

</details>

### 运行命令

| 实验组 | 命令 |
|---|---|
| 单独复现 Pilot P1–P3 | `python -m experiment pilot --workers 24 --resume` |
| 正式实验，含预检、调参、T9 和规模评估 | `python -m experiment formal --workers 24 --resume` |
| 全部矩阵博弈实验 T1–T12 | `python -m experiment theory --workers 24 --resume` |
| 实验清单与依赖 | `python -m experiment --list` |
| 开发实验进度与预计剩余时间 | `python -m experiment pilot --status --workers 24` |
| 汇总表与论文图表 | `python -m analysis` |

`formal` 直接使用选定的训练配置，无需先运行 Pilot。若只想从已发布的数据重建 Pilot 表格，将 `results/pilot/pilot.zip` 解压到空目录，再运行 `python -m experiment pilot --output-root <解压目录> --resume`。

`--workers` 指定并行进程数。终端显示当前实验、各阶段及运行中任务的进度和预计剩余时间，`--no-progress` 切换为普通日志。

`--resume` 按任务名和配置复用已完成的结果，补跑新增、中断或失败的任务。省略该选项会重置对应实验的任务记录。续跑不检查源码或依赖版本。若要用相同配置比较不同实现，请用 `--output-root` 分开保存结果。

### 输出

- `experiment/outputs-v2/<实验名>/summary.md` 保存实验报告，`cells.jsonl` 记录各任务状态。
- `analysis/outputs-v2/` 保存分析表和图件。默认路径下，若某项理论实验尚无新版目录，分析程序可从 `experiment/outputs/` 读取保留的 T1–T8、T10–T12 结果。使用自定义目录时，实验和分析命令需指定相同的 `--output-root`。
- `--smoke` 采用缩减预算验证流程，结果独立写入 `.tmp/experiment-smoke-v2/`。

### 测试

```powershell
python -m pyright experiment analysis
python -m pytest experiment/tests analysis/tests -q -p no:cacheprovider
```
