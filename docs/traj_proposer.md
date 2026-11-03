# ERP 短轨迹提案头

Phase 2a：ERP RGB（可选同外参 Depth）给固定曲率锚点打分，再加一个小的终点残差，发出 K=6 条机体系短轨迹（x 前、y 左，默认不超过 1.5 m）。指令不进这个头，留给后面的 Jev 选择。这里不改现有 CWP 通路，也不加载 Jev / Intern-Decision 权重。

几何基线 `traj_lattice` 不看图像：同样的常曲率库，按清距、前向进度和直线性打分，再做角向 NMS。对照的是「学习头有没有比这条几何排序更贴近专家局部轨迹」，不是 Habitat 闭环 SR。本仓库这次没有跑 Habitat，指标里 `habitat_closed_loop` 为 false。

## 训练池

只用 `train`。`val_unseen` 在读取 JSONL、VLN-CE 标注和 PanoVLN 场景 id 时会被拒绝。PanoVLN 的 `general_vln_dataset/panovln/train.json(.gz)` 文件名是 train，里面仍混有 `scene_id` 以 `val/` 开头的 HM3D 场景，导出时丢掉。评测用的是 train 场景 holdout，不是 val。

已知本地标注：

- R2R：`$VLNCE_DATA_ROOT/R2R_VLNCE_v1-3_preprocessed/train/train_gt.json.gz`
- RxR：`$VLNCE_DATA_ROOT/RxR_VLNCE_v0/train/train_guide_gt.json.gz`
- 默认 `VLNCE_DATA_ROOT=/data/yinxin/VLN-CE/data/datasets`
- PanoVLN 根目录默认 `/data/yinxin/PanoVLN`，也可设 `PANOVLN_DATA_ROOT`

公开的 `wangzhen-w/PanoVLN` 数据集有 JSON/JSONL，没有全景字节。README 写明全景要从 MP3D/HM3D 另渲。没有对齐的 ERP 时，只能做曲率栅格对专家折线的几何对比，不能更新网络。

## 冒烟

在仓库根目录：

```bash
./scripts/train_traj_proposer.sh
```

默认 `MODE=smoke`：写合成探针（把局部轨迹画进 64×128 的假 ERP，再可选一条侧向深度障碍），训练小网络，把指标写到 `outputs/traj_proposer/smoke/metrics.json`。探针准确率只说明训练环能拟合这条画出来的曲线，不是导航成绩。

指标至少包括 `train_loss`、`oracle_pick_accuracy`、`endpoint_l2_net`、`endpoint_l2_lattice`、`endpoint_l2_oracle`、`coverage_at_1m`、`coverage_at_0_3m`、`empty_candidate_rate`。`endpoint_l2_oracle` 是锚点库本身能贴多近；lattice 是无网络排序；net 是学习头发出的 top-1。1 m 覆盖率在短轨迹上很容易饱和，0.3 m 更能看出两者差别。

## 这次云端跑到哪一步

1. 合成探针训练已跑通，结果在 `outputs/traj_proposer/smoke/metrics.json`。seed 0、16 个 epoch、train 内 2 个场景做 holdout：`train_loss` 从约 3.09 降到 0.629，holdout 上 oracle 锚点命中率 0.5625（21 个锚点的随机水平约 0.05），终点误差 net 0.329 m、lattice 0.422 m、oracle 锚点 0.053 m，空候选率 0。这只说明网络读得懂画在图上的曲线。
2. 公开 PanoVLN 标注能下到专家 `reference_path`，但没有全景图，不能更新网络。`outputs/traj_proposer/panovln_train_geo/metrics.json` 是其中 60 条 **train/** 场景（文件里另有 9939 条 `val/` 已丢弃）的几何基线：空候选率 0，1 m 覆盖率 0.996，最佳锚点终点误差 0.090 m，无网络排序的 top-1 是 0.277 m。锚点库盖得住专家局部轨迹，直线优先的排序盖不住。
3. 本环境没有 R2R/RxR 的 `/data/yinxin` 标注，也没有 Habitat/MP3D，没有闭环 SR。

```bash
cd /data/yinxin/AgentDecision
export VLNCE_DATA_ROOT=/data/yinxin/VLN-CE/data/datasets
export PANOVLN_DATA_ROOT=/data/yinxin/PanoVLN
export AGENTDECISION=/data/yinxin/AgentDecision
# INTERNAV_PYTHON 多半是 Habitat 环境。没有 torch 时改用带 torch 的解释器。
export TRAJ_PYTHON="${INTERNAV_PYTHON:-python3}"
OUT=outputs/traj_proposer/smoke LIMIT=64 EPOCHS=16 DEVICE=cpu \
  ./scripts/train_traj_proposer.sh
```

依赖：`numpy`。训练还要 `torch` 和 `pillow`。只跑几何基线时可以没有 torch。

## 真实标注

有 R2R/RxR train 的 gt、但还没有渲染好的 ERP 时，只出几何指标：

```bash
MODE=vlnce LIMIT=60 OUT=outputs/traj_proposer/vlnce_geo \
  ./scripts/train_traj_proposer.sh
```

指定一份标注（同样会丢掉 val/unseen 场景）：

```bash
python -m agentdecision.traj_train --mode geo \
  --gt-json /data/yinxin/PanoVLN/general_vln_dataset/panovln/train.json.gz \
  --dataset panovln --limit 60 \
  --output outputs/traj_proposer/panovln_geo
```

已经有「RGB 路径 + 机体系 `gt_pts`」的 JSONL 时才更新网络。样本字段是 `id,split,scene_id,rgb,depth,gt_pts`，不要放 instruction；读入时若带了 instruction 会丢掉，不会进 `TrajProposerNet.forward(rgb, bev)`。

```bash
MODE=jsonl OUT=outputs/traj_proposer/jsonl \
  ./scripts/train_traj_proposer.sh --jsonl /path/to/train.jsonl
```

脚本会把额外参数原样传给 `python -m agentdecision.traj_train`。

单测：

```bash
PYTHONPATH=src python -m unittest tests.test_traj_proposer
```
