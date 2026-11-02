# 跑一步

在 `AgentDecision` 下执行。默认不加载权重。

```bash
PYTHONPATH=src python -m agentdecision --episode demo --instruction "Walk down the hall and stop near the chair."
PYTHONPATH=src python tests/test_harness_step.py
```

`--points` 是 JSON 列表，每项 `[distance_m, angle_ccw_rad, score]`，与 `feasibility_demo.cwp_candidates` 相同。

## R2R / RxR 强化学习

`scripts/rl_official.sh` 默认从 `outputs/sft/official-003/20261011192310/hf-870` 出发，使用 R2R-CE 和 RxR-CE guide 的 `train` 集；不使用 `val_seen` 或 `val_unseen` 更新参数。RxR 默认英语，可用 `RXR_LANG=en|hi|te|all` 切换。池中两个数据集按 1:1 抽样，数量不足时由另一数据集补足；仿真使用各自的配置（R2R 转向 15°、RxR 转向 30°）。训练池来自原始数据，而不是旧的验证集混合池。不要把非训练集文件传给建池命令，也不要手工把验证集标记为 `train`。

训练集统计、默认可达性过滤、四卡分工、覆盖率与已知缺口见 [RL pipeline 审计](RL_PIPELINE.md)。训练池本身为 train 并不能证明起始 SFT checkpoint 无验证集污染；正式评测前应核对数据血缘。

需要可用的 Habitat/InternNav 仿真解释器、包含模型依赖的策略解释器、场景和 CWP 权重，以及 CUDA GPU。两个解释器可通过环境变量覆盖。首次启动自动构造训练池，输出到独立目录，不修改初始 checkpoint：

```bash
cd /data/yinxin/AgentDecision
export POLICY_PYTHON=/path/to/policy/bin/python
export INTERNAV_PYTHON=/path/to/habitat/bin/python
# 先用小批次验证，再按显存和资源调整；GPU 编号为物理编号。
TRAIN_GPU=3 HABITAT_GPUS=0,1 RXR_LANG=en ROUNDS=1 LIMIT=2 SAVE_EVERY=1 \
  ANCHORS_PER_EPISODE=1 GROUP_SIZE=2 MAX_DECISIONS=3 EPOCHS=1 \
  OUT=outputs/rl-smoke ./scripts/rl_official.sh
```

可用 `CHECKPOINT`、`POOL`、`OUT`、`ROUNDS`、`START_ROUND`、`LIMIT`、`EPOCHS`、`SAVE_EVERY`、`SEED`、`LR`、`GROUP_SIZE`、`ANCHORS_PER_EPISODE` 和 `MAX_DECISIONS` 覆盖默认值。小决策步数仅用于冒烟测试。`POOL` 必须包含显式的 `dataset`、`split=train`、`scene_id`、`episode_id`，RxR 还要包含 `language`；启动时会拒绝其他切分、重复 ID 和语言不匹配。手动执行 `PYTHONPATH=src "$POLICY_PYTHON" -m agentdecision.rl.pool --output outputs/rl-r2r-rxr/train-en.jsonl --rxr-lang en` 会建未经过可达性过滤的池；启动脚本自动建池时则可能附加可达性过滤，已有池会直接复用。

每个更新 epoch 后会抽样检查近似 KL 和超出裁剪区间的比例；默认超过 0.2 或 0.5 即中止，不保存发生漂移的本轮模型。可通过 `MAX_APPROX_KL`、`MAX_CLIP_FRACTION` 调整；触发后应降低 `LR`，从上一个安全 checkpoint 启动到新的输出目录，而不是继续使用已中止进程的权重。这是经验性防护，不保证性能或防止所有退化。

每个 episode 先生成贪心轨迹，从同一锚点状态采样 `GROUP_SIZE` 个分支；用分支回报的组内中心化优势更新选择策略，视觉参数冻结。默认 `GROUP_SIZE=16`。日志在输出目录的 `rounds.jsonl`，模型在 `hf-roundN`；如果所有分支回报相同就不更新，也不会生成新 checkpoint。采样指标不是验证集成绩。当前仅保存模型和 tokenizer，**不保存优化器状态**：指定 `CHECKPOINT=.../hf-roundN START_ROUND=N+1` 只能重启优化器继续，不是精确断点续训。多线程 GPU 采样顺序不保证完全可复现。

默认复用同一锚点内内容完全一致的请求的推理结果；每个分支仍独立采样，后续决策不复用。更新和 KL 检查也对内容一致的请求共享前向，梯度仍按分支样本数求均值。图片按文件内容判定，选项顺序不同不会合并。设置 `RL_REUSE_ANCHOR=0` 可关闭上述复用做对照。日志中的 `anchor_cache_hits`、`anchor_cache_misses`、`loss_forwards`、`stats_forwards`、`collection_seconds` 和 `update_seconds` 可用于比较；缓存命中取决于实际请求是否相同，不保证固定加速比。

当训练实际更新并生成 checkpoint 后，使用独立输出目录，对初始模型和新 checkpoint 分别在相同的验证 episode 上评测；以下为单卡小样本示例：

```bash
export INTERN_DECISION_PYTHON="$POLICY_PYTHON"
CHECKPOINT=outputs/rl-smoke/hf-round0 EPISODES=20 GPUS=0 \
  DATASET=r2r OUT=outputs/rl-eval-r2r bash scripts/eval.sh
CHECKPOINT=outputs/rl-smoke/hf-round0 EPISODES=20 GPUS=0 \
  DATASET=rxr RXR_LANG=en OUT=outputs/rl-eval-rxr bash scripts/eval.sh
```

将 `CHECKPOINT` 改回初始模型并换一个输出目录即可测基线。正式比较应使用相同 episode 集及完整评测；训练分支奖励使用自定义距离/楼层规则，不等同于官方评测指标。

Intern-Decision 用 `intern_decision_cudnn915`（PyTorch 2.9.1+cu128，cuDNN 9.15.1）。这个环境里 bfloat16 的 patch Conv3d 走 cuDNN。旧环境 `intern_decision` 的 cuDNN 9.10 会落到 `slow_conv_dilated3d`，单次决策大约 2 秒。

`val_unseen` 全量评测走原始 Conv3d。仿真仍用 `internnav_vlnce`，只有 Jev worker 用新解释器：

```bash
CHECKPOINT=outputs/sft/official-003/20261011192310/hf-870 \
  GPUS="1 3" DATASET=r2r OUT=outputs/vlnce_val_unseen_official003_cudnn915 \
  bash scripts/eval.sh
```

环境变量：

- `AGENT_DECISION_BACKEND=stub`（默认）或 `hf`
- `INTERN_DECISION_PYTHON=/home/yinxin/miniconda3/envs/intern_decision_cudnn915/bin/python`
- `INTERN_DECISION_CHECKPOINT=/data/yinxin/models/Intern-Decision-4B`
- `AGENT_DECISION_DEVICE=cuda`
- `AGENT_DECISION_DTYPE=bfloat16`
- `AGENT_DECISION_IMAGES=1` 时把当前 `rgb_path` 放进请求
- 视觉 patch 使用原始 Conv3d
- `JEV_IMAGE_SHM=1` 启用共享内存传决策图；推理进程使用各自的临时 BMP。`scripts/eval.sh` 默认关闭，使用 JPEG
- CWP 前向固定为 fp32
- `CWP_BATCH_RENDER=1` 时十二个视角一次渲染。默认仍是逐视图渲染
- `CWP_BACKEND=stub`（默认，无点时给固定峰值）、`adapter`（只读 points/heatmap）、`trm`（有 12 张深度图才前向）
- `CWP_ROOT=/data/yinxin/temp/Discrete-Continuous-VLN`
- `FEASIBILITY_DEMO=/data/yinxin/temp/feasibility_demo`
- `CWP_DEVICE=cpu`

`hf` 使用 checkpoint 旁的 `inference.py` 里的 `DecisionEngine`。`trm` 使用 `feasibility_demo.run_preview.load_cwp` 和 `cwp_candidates`。两者都是调用时才导入，失败不会下载权重。

## PanoVLN + CWP（实验适配）

官方 PanoVLN 的训练目标是离散动作，不是选点；此实验是未经微调的零样本适配。复用 AgentDecision 的 state、候选描述、选点历史和 choice 信封，但输出格式是直接生成 `{"waypoint":"1"}` 或 `{"waypoint":"STOP"}`，而不是 Jev 的选项符号。显示编号从 1 开始，执行前映射回从 0 开始的 CWP 索引。PanoVLN 仓库内构建选点 prompt，并复用原生 chat template、图像预处理、Qwen `generate` 和解码；没有强制 JSON 前缀、候选 logits 排序或动作投影。不返回模型概率，AgentDecision 里的 confidence 0 仅为无置信度信息的占位值；非法输出原文写入日志后停止，绝不回退 CWP 得分。没有 CWP 点时左转两步。

视觉输入为 ERP RGB 全景，使用 PanoVLN 原生图像预处理和历史选帧：保留最近 100 个原子步帧，选取最多 10 个历史帧加当前帧；仅当前帧标记 CWP 数字。PanoVGGT 也接收当前标注帧。标记根据 CWP 相对方位、水平距离和传感器高度投影到假设的水平地面，不检测遮挡或高度差；靠近 ERP 接缝或被模型底部裁剪的标记会向内移动以保证可见。执行器仍为 AgentDecision 的 CWP 执行器，距离上限为 1 m。这不是原生 PanoVLN 论文评测，不保证符合其训练分布；旧 logits 实验结果不能视为原生生成结果。

仿真使用现有 `internnav_vlnce` 环境；推理默认使用 `/data/yinxin/envs/panovln/bin/python`、`/data/yinxin/models/PanoVLN` 和 SDPA。该推理环境依赖 `intern_decision_cudnn915` 的系统包，并安装 Transformers 5.5、OmegaConf、timm。checkpoint 来源为 `wangzhen-w/PanoVLN`，revision `b750c4b797b49e0adb38a0af4cf687410de50688`；使用前请遵守模型卡中的 Matterport Academic Use 条款。

```bash
cd /data/yinxin/AgentDecision
PYTHONPATH=src MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet \
  /home/yinxin/miniconda3/envs/internnav_vlnce/bin/python -m agentdecision.panovln_eval \
  --gpu 0 --episodes 1 --split val_unseen --output outputs/panovln-cwp-smoke
```

使用新的输出目录；`--episodes 100000` 可请求全部可用 episode，`--id-file` 可指定与其他实验相同的 scene/episode。`--max-steps` 仅用于缩短 smoke test，不能将结果与完整评测比较。`config.json`、`decisions.jsonl`、`progress.json` 和 `result.json` 记录实验设置、原始生成、标记像素和 ID 映射、规划动作及 SR/SPL/NE；`annotated_examples/` 保存各 episode 第一帧。当前只支持单 GPU、单 worker，且不支持断点续跑。默认步数限制为 500，成功距离为 3 m；进行比较时应核对相同 episode 集、观测、动作执行规则及训练数据来源。
