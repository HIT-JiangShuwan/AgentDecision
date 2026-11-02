# AgentDecision RL pipeline 审计

本记录基于当前本地代码与数据，统计于 2026-10-31。RL 的训练池仅包含 train 标记，并不证明起始 checkpoint 的上游数据无验证集污染。本轮没有启动长期训练。

## 数据与覆盖

| 本地 VLN-CE train | episode 数 | 场景数 |
| --- | ---: | ---: |
| R2R | 10,819 | 61 |
| RxR guide 全语言 | 60,300 | 59 |
| RxR 英语（en-US 6,660 + en-IN 13,336） | 19,996 | — |
| RxR 印地语（hi-IN） | 20,221 | — |
| RxR 泰卢固语（te-IN） | 20,083 | — |

这里的 episode 是预处理文件中每条 `episodes` 记录，不是去重后的物理路径或指令数；RxR 默认只选英语，`RXR_LANG=all` 才包含三种语言。`rl_official.sh` 首次建池时，如果默认 R2R 可达性文件存在会自动筛选 R2R；当前文件与原始 R2R train 交集为 5,953，默认没有 RxR 可达性文件，因此新建的英语池为 R2R 5,953 + RxR 19,996。这个集合是既有离散搜索的成功子集，不代表 R2R 全量。池一旦存在，脚本直接复用，不会因语言、过滤文件或源数据变化重新构建；需要用新路径显式重建，保存源文件和池的校验和与统计信息。

默认每轮随机抽 24 条，两个数据集各 12 条，轮内不重复、轮间可重复，`ROUNDS=100` 最多抽 2,400 次，并不保证全量覆盖。按当前英语池、`SEED=0`、100 轮运行实际的选样函数离线复算：R2R 1,200 次抽取覆盖 1,102 条（18.51% 的过滤池），RxR 1,200 次覆盖 1,165 条（5.83%）。这只是数据抽样模拟，不是训练结果；顺序、源数据或配置变化会改变数字。如果持续严格 1:1，即使 RxR 不重复，覆盖英语 RxR 也至少需要 1,667 轮；全语言 RxR 至少需要 5,025 轮。当前并不实现无重复遍历，实际所需轮数无法用此下界保证。

明确需要全量而不是默认筛选时，可先在新路径构建池，再传给启动脚本；不要复用已经存在的池：

```bash
cd /data/yinxin/AgentDecision
export POLICY_PYTHON=/home/yinxin/miniconda3/envs/intern_decision_cudnn915/bin/python
PYTHONPATH=src "$POLICY_PYTHON" -m agentdecision.rl.pool \
  --output outputs/rl-full/train-en.jsonl --rxr-lang en
```

全语言用不同的新路径和 `--rxr-lang all`，运行脚本时还需设置匹配的 `RXR_LANG=all`。全量池不意味着调度器会全量遍历；包含未通过离散搜索的 episode，也不意味着这些 episode 在当前动作空间下可达。

## 当前执行链

1. [建池与抽样](src/agentdecision/rl/pool.py)：读取本地 train gzip，按语言过滤、可选按搜索结果过滤；每轮按数据集均衡随机抽样。`pass_rate` 初始为 0.5，当前训练不会动态更新，故默认没有实现难度课程。
2. [采样与更新协调](src/agentdecision/rl/train.py)：每个 Habitat GPU 一个子进程；每条 episode 先贪心 rollout，按停靠、距离和选项间隙选最多 4 个锚点；每个锚点从快照恢复并生成 16 条分支。首个锚点动作温度 1，后续 0.5；同奖励组跳过。
3. [奖励](src/agentdecision/rl/snapshot.py)：基于自定义成功、SPL、终点测地距离、步数、停止和锚点距离改善；组内减去均值，不除标准差。成功需要主动停止、测地距离不超过 3 米且高度差不超过 1 米。
4. [策略优化](src/agentdecision/rl/policy.py)：只训练锚点动作的联合对数概率，使用非对称裁剪损失，并不等同完整的 DAPO 实现。视觉参数冻结；策略为单卡 BF16，CPU 保留 FP32 master 和 AdamW 状态。相同锚点输入复用前向；每 epoch 后抽样检查近似 KL 和 clip fraction，超限停止且不保存该轮。
5. [评测](src/agentdecision/habitat_eval.py)：独立运行相同 ID 的 baseline/candidate，读环境指标 SR、SPL、NE 和可用时的 nDTW/SDTW。训练 reward 的自定义成功、距离及路径长度与环境评测并非完全等价；训练默认最多 50 次高层决策，评测按环境步数上限执行，两者不是相同单位。

默认每轮最多 24 条贪心轨迹 + 24 × 4 × 16 = 1,536 条分支，合计 1,560 条 rollout，100 轮的上限为 156,000 条；实际取决于锚点数、提前停止和异常。分支可继续执行多个高层决策，不能把 rollout 数直接视作模型前向次数。日志中分支 SR/NE 等仅统计奖励有差异的有效组，不能当作全部分支或官方验证成绩。`collection_seconds` 不包括该轮 worker 启动阶段。

## 四张 A800 80GB 的实际用法

当前脚本默认 `TRAIN_GPU=3 HABITAT_GPUS=2`：一张卡训练/策略推理，一张卡运行 Habitat。可在确认空闲且有使用许可后，将 Habitat 配成 `0,1,2`，策略保持 `3`；物理卡号不能重叠。策略采样的模型前向受锁串行，三个 worker 只能并行仿真并共享一张策略卡；这是 **1 trainer + 3 simulator**，不是四卡 DDP/FSDP，也不保证三倍吞吐。每轮会重新创建 worker，场景初始化有额外成本。训练卡还需容纳 BF16 权重、梯度和激活，CPU 需容纳 FP32 master、梯度及 AdamW 动量状态和序列化开销；实际峰值需实测，不能简单按 4 × 80GB 显存合并。

先做小规模冒烟，以下仅为诊断配置，不是推荐收敛超参；必须使用新输出目录并等卡空闲：

```bash
TRAIN_GPU=3 HABITAT_GPUS=0,1,2 RXR_LANG=en \
  POOL=outputs/rl-full/train-en.jsonl OUT=outputs/rl-full-smoke \
  WANDB_DISABLED=1 ROUNDS=1 LIMIT=3 SAVE_EVERY=1 \
  ANCHORS_PER_EPISODE=1 GROUP_SIZE=2 MAX_DECISIONS=3 EPOCHS=1 \
  ./scripts/rl_official.sh
```

短决策上限只用于检查 IPC/显存/执行链，不代表有效训练：若没有非零组优势则不会更新或保存。当前 GPU 曾处于满负载，不能在共享资源忙时直接启动。建议按固定 episode、相同 checkpoint 比较 `GROUP_SIZE=4/8/16`、锚点 1/2/4，记录有效组率、每次有效更新的耗时、GPU 利用率、内存峰值、KL 和验证指标，再决定训练规模；不要仅凭显存大小定 group。组大小和锚点数会改变数据分布及梯度，必须做消融。

## 完备性及优先级

- **P0，数据隔离与血缘**：当前建池检查的是标记，不能验证手工提供的 JSONL 是否真实来自 train。旧 [merge_sft](src/agentdecision/dagger/merge_sft.py) 包含验证切分，旧 [onpolicy](src/agentdecision/dagger/onpolicy.py) 也涉及验证场景；默认起点 checkpoint 的完整训练数据血缘未核实。应核对源数据、hash、episode 身份和场景划分；若被污染，重新训练干净起点并保留真正独立的验证/测试集。不要据此断言现行 RL 池本身包含验证集。
- **P0，训练可恢复与漂移**：仅保存模型和 tokenizer，没有优化器、CPU master、随机数、采样游标；`START_ROUND` 加 checkpoint 是重启优化器，不是精确恢复。漂移检查在 optimizer step 后执行，超限抛错并不把内存模型回滚，进程应退出并从上一个安全 checkpoint 重新启动。应原子保存完整状态与数据清单，记录失败和恢复测试。
- **P1，覆盖与数据分布**：实现按数据集/场景/语言可复现的无放回 epoch 和游标，明确耗尽时补位、采样权重与跨 epoch 重采样策略；记录唯一覆盖率及过滤前后数量。可达子集建议作为课程或消融而非隐式全量，另外跟踪失败与不可达原因。
- **P1，奖励与评测**：对同一快照恢复轨迹逐项比对环境的成功、SPL、NE 与停止行为，并在固定 train 样本验证快照、随机性和路径长度。RxR 还需考察参考路径 nDTW/SDTW；可探索归一化的轨迹对齐奖励，使用相同轨迹做消融，注意不要使用验证集数据训练。记录分支回报分布、有效组率、梯度范数及 KL；现有 sampled approx KL 与 clip guard 只是经验性保护。
- **P1，吞吐与资源**：首先测策略前向、编码、仿真、IPC、CPU optimizer 和 worker 初始化的墙钟耗时。优先尝试常驻 worker、按 scene 分桶、异步采样/微批推理及限定策略版本；若训练显存或吞吐成为瓶颈再评估 LoRA、DDP/FSDP 或 rollout 推理副本，需验证一致性、版本切换和显存，不能把这些当作当前已实现能力。
- **P2，训练调度与验证**：按数据集、语言、场景和难度分层追踪；补充周期性固定验证集评测、checkpoint 选择、失败恢复、环境版本与配置记录。评测时两模型需使用相同 ID 和 harness，并分别报告 R2R/RxR 指标。

## 清理范围

旧 `agentdecision.rl.branch` 命令和 `choose_episodes` 只服务过去的留出集抽样，其中旧的混合权重允许采样验证切分；当前训练链使用 `pool.select_train_rows` 并拒绝非 train，已移除旧入口、权重及不再使用的旧漂移辅助函数。`split_quota` 现在要求调用方显式传权重。保留仍供评测、DAgger 或测试使用的脚本和模块，不按“未被其他模块 import”贸然删除独立 CLI；没有删除模型、数据、日志或历史产物。
