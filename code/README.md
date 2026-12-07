# code —— 核心算法程序

本目录是课程报告《一种几何提议与结构化闭集决策解耦的连续视觉语言导航方法及系统》的**算法程序**，
实现 CWP（候选路点预测器）+ Jev（结构化闭集决策）的闭环复现与评测。

> 本目录**不包含**报告排版（Word）、附图绘制与数据整理脚本；这些属于报告制作与数据交付环节，不在算法程序范围内。

## 环境

- Windows 10/11 / Linux，Python 3.12+
- 仅依赖 `numpy`、`pandas`，无网络、无 GPU、无第三方非标准库

```bash
pip install -r requirements.txt
```

## 目录

```
code/
├── navchoice/
│   ├── config.py        # 超参与随机种子
│   ├── geometry.py      # 栅格、射线、测地距离、位姿与极坐标 bin
│   ├── scenes.py        # 2.5D 场景生成（24 个：12 训练 / 6 val-seen / 6 val-unseen）
│   ├── render.py        # 12 视角 RGB-D 前向渲染
│   ├── env.py           # 仿真环境与 VLN-CE 动作空间
│   ├── cwp.py           # 120×12 热图 → NMS ≤5 峰值（冻结提议器）
│   ├── jev.py           # 闭集结构化打分（两问一次前向）
│   ├── skills.py        # select / recover / stop-check 技能提示
│   ├── gate.py          # 确定性条款门控（hold / rejected-stop）
│   ├── executor.py      # 整圈转向 + ≤4×0.25 m 限幅执行器
│   ├── astar.py         # 同图 A* 搜索标注 + 回放校验
│   ├── episodes.py      # 情节生成与指令组织
│   ├── dataset.py       # hop 级图文对构造
│   ├── train_loop.py    # SFT + DAPO 训练
│   ├── policies.py      # 主方法与消融方法封装
│   ├── metrics.py       # SR / SPL / NE / OS、覆盖率等指标
│   ├── result_export.py # 评测结果导出（长表 CSV，供归档/绘图）
│   └── selfcheck.py     # 74 项自检断言
├── scripts/
│   ├── run_all.py       # 一键复现（数据 → 训练 → 评测 → 表格）
│   ├── make_dataset.py  # 场景/情节/A* 标注/hop 图文对
│   ├── train.py         # SFT + DAPO
│   └── run_eval.py      # 主结果 / 消融 / 门控 / 时延 / 覆盖诊断
└── requirements.txt
```

## 运行

```bash
python -m navchoice.selfcheck      # 74 项断言，< 3 s
python -m navchoice                # 最小演示：场景→渲染→CWP→闭环
python scripts/run_all.py          # 一键复现全部实验表，≈80 s（单核 CPU）
python scripts/run_all.py --quick  # 快速验证，≈30 s
```

固定随机种子 `20261207`，两次运行结果一致。

## 主要结果（val-unseen 60 情节，等效仿真）

| 方法 | SR / % | SPL / % | NE / m |
|---|---|---|---|
| 本方法（CWP+Jev+门控） | 76.7 | 73.6 | 2.65 |
| 无门控 | 50.0 | 49.6 | 4.17 |
| 无结构化决策 | 0.0 | 0.0 | 10.27 |
| 无 A* 标注（测地标签） | 1.7 | 1.7 | 9.95 |

> 本实现为课程级等价复现：不包含原文献的 4B 权重与 Habitat/Matterport3D 场景，
> 以等效仿真环境 PolarNav-Sim 与等效结构化打分器 Jev-Lite 实现同一接口、流程与指标定义。

## 许可

MIT
