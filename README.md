<div align="center">

# AgentDecision

**一种几何提议与结构化闭集决策解耦的连续视觉语言导航方法及系统**

CWP（候选路点预测器）+ Jev（结构化闭集决策）· 课程报告与演示数据

[![Report](https://img.shields.io/badge/课程报告-Word%20%2F%20PDF-2F6BB0)](#-报告文档)
[![Videos](https://img.shields.io/badge/演示视频-36%20段-4F8A3D)](#-演示视频)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](code/README.md)

<img src="images/banner.png" width="100%">

</div>

> 课程：数据分析与特征提取（模拟专利撰写）　院系：航天学院 控制科学与工程　指导教师：张淼　学期：2026 年秋
>
> 本仓库为课程报告《一种几何提议与结构化闭集决策解耦的连续视觉语言导航方法及系统》的**成果展示主页**，
> 包含报告文档、36 段交互录屏演示、关键帧与附图，以及可复现的核心算法程序。

---

## 📄 报告文档

| 文档 | 说明 |
|---|---|
| [课程报告（Word）](docs/2026秋-课程报告-说明书.docx) | 含模板封皮、任务书、权利要求书、说明书摘要、说明书（图 1–图 6、表 1–表 7） |
| [课程报告（PDF）](docs/2026秋-课程报告-说明书.pdf) | 与 Word 版内容一致，共 29 页 |

**核心结果**（等效仿真环境 PolarNav-Sim，val-unseen 60 情节）：

| 指标 | 本方法 | 无门控 | 无结构化决策 | 无 A* 标注 |
|---|---|---|---|---|
| 成功率 SR / % | **76.7** | 50.0 | 0.0 | 1.7 |
| SPL / % | **73.6** | 49.6 | 0.0 | 1.7 |
| NE / m | **2.65** | 4.17 | 10.27 | 9.95 |
| 单次决策时延（CPU） | **1.26 ms** | — | — | — |

---

## 🎬 演示视频

以下 12 段为带逐字指令转录的样例片段，点击封面即可播放/下载；全部 36 段见[视频清单](#全部视频)。

| | | | |
|---|---|---|---|
| <a href="videos/01_2azQ1b91cZZ_10.mp4"><img src="images/keyframes/C01.jpg" width="400"></a><br>**C01** · 20s · 01_2azQ1b91cZZ_10.mp4 | <a href="videos/11_2azQ1b91cZZ_1288.mp4"><img src="images/keyframes/C11.jpg" width="400"></a><br>**C11** · 29s · 11_2azQ1b91cZZ_1288.mp4 | <a href="videos/21_2azQ1b91cZZ_1381.mp4"><img src="images/keyframes/C21.jpg" width="400"></a><br>**C21** · 29s · 21_2azQ1b91cZZ_1381.mp4 | <a href="videos/22_8194nk5LbLH_1211.mp4"><img src="images/keyframes/C22.jpg" width="400"></a><br>**C22** · 18s · 22_8194nk5LbLH_1211.mp4 |
| <a href="videos/23_8194nk5LbLH_400.mp4"><img src="images/keyframes/C23.jpg" width="400"></a><br>**C23** · 17s · 23_8194nk5LbLH_400.mp4 | <a href="videos/24_8194nk5LbLH_730.mp4"><img src="images/keyframes/C24.jpg" width="400"></a><br>**C24** · 29s · 24_8194nk5LbLH_730.mp4 | <a href="videos/25_EU6Fwq7SyZv_426.mp4"><img src="images/keyframes/C25.jpg" width="400"></a><br>**C25** · 20s · 25_EU6Fwq7SyZv_426.mp4 | <a href="videos/26_EU6Fwq7SyZv_502.mp4"><img src="images/keyframes/C26.jpg" width="400"></a><br>**C26** · 17s · 26_EU6Fwq7SyZv_502.mp4 |
| <a href="videos/27_EU6Fwq7SyZv_971.mp4"><img src="images/keyframes/C27.jpg" width="400"></a><br>**C27** · 21s · 27_EU6Fwq7SyZv_971.mp4 | <a href="videos/28_QUCTc6BB5sX_334.mp4"><img src="images/keyframes/C28.jpg" width="400"></a><br>**C28** · 29s · 28_QUCTc6BB5sX_334.mp4 | <a href="videos/32_QUCTc6BB5sX_538.mp4"><img src="images/keyframes/C32.jpg" width="400"></a><br>**C32** · 18s · 32_QUCTc6BB5sX_538.mp4 | <a href="videos/36_QUCTc6BB5sX_1228.mp4"><img src="images/keyframes/C36.jpg" width="400"></a><br>**C36** · 25s · 36_QUCTc6BB5sX_1228.mp4 |

<a id="全部视频"></a>

<details>
<summary><b>全部 36 段视频清单（点击展开）</b></summary>

| 片段 | 文件 | 时长/s | 分辨率 | 大小/MB | 链接 |
|---|---|---|---|---|---|
| C01 | 01_2azQ1b91cZZ_10.mp4 | 20.2 | 2400×1010 | 2.22 | [▶ 播放/下载](videos/01_2azQ1b91cZZ_10.mp4) |
| C02 | 02_2azQ1b91cZZ_16.mp4 | 24.8 | 2400×1010 | 3.50 | [▶ 播放/下载](videos/02_2azQ1b91cZZ_16.mp4) |
| C03 | 03_2azQ1b91cZZ_168.mp4 | 19.7 | 2400×1010 | 2.62 | [▶ 播放/下载](videos/03_2azQ1b91cZZ_168.mp4) |
| C04 | 04_2azQ1b91cZZ_1816.mp4 | 13.8 | 2400×1010 | 1.36 | [▶ 播放/下载](videos/04_2azQ1b91cZZ_1816.mp4) |
| C05 | 05_2azQ1b91cZZ_542.mp4 | 21.3 | 2400×1010 | 2.74 | [▶ 播放/下载](videos/05_2azQ1b91cZZ_542.mp4) |
| C06 | 06_2azQ1b91cZZ_1573.mp4 | 21.8 | 2400×1010 | 2.87 | [▶ 播放/下载](videos/06_2azQ1b91cZZ_1573.mp4) |
| C07 | 07_2azQ1b91cZZ_364.mp4 | 20.2 | 2400×1010 | 1.98 | [▶ 播放/下载](videos/07_2azQ1b91cZZ_364.mp4) |
| C08 | 08_2azQ1b91cZZ_215.mp4 | 19.7 | 2400×1010 | 1.96 | [▶ 播放/下载](videos/08_2azQ1b91cZZ_215.mp4) |
| C09 | 09_2azQ1b91cZZ_718.mp4 | 16.8 | 2400×1010 | 1.68 | [▶ 播放/下载](videos/09_2azQ1b91cZZ_718.mp4) |
| C10 | 10_2azQ1b91cZZ_1049.mp4 | 23.0 | 2400×1010 | 3.32 | [▶ 播放/下载](videos/10_2azQ1b91cZZ_1049.mp4) |
| C11 | 11_2azQ1b91cZZ_1288.mp4 | 29.0 | 2400×1010 | 3.11 | [▶ 播放/下载](videos/11_2azQ1b91cZZ_1288.mp4) |
| C12 | 12_2azQ1b91cZZ_1087.mp4 | 19.0 | 2400×1010 | 1.84 | [▶ 播放/下载](videos/12_2azQ1b91cZZ_1087.mp4) |
| C13 | 13_2azQ1b91cZZ_1189.mp4 | 28.2 | 2400×1010 | 4.06 | [▶ 播放/下载](videos/13_2azQ1b91cZZ_1189.mp4) |
| C14 | 14_2azQ1b91cZZ_1215.mp4 | 23.0 | 2400×1010 | 3.25 | [▶ 播放/下载](videos/14_2azQ1b91cZZ_1215.mp4) |
| C15 | 15_2azQ1b91cZZ_266.mp4 | 25.3 | 2400×1010 | 2.46 | [▶ 播放/下载](videos/15_2azQ1b91cZZ_266.mp4) |
| C16 | 16_2azQ1b91cZZ_979.mp4 | 24.7 | 2400×1010 | 3.09 | [▶ 播放/下载](videos/16_2azQ1b91cZZ_979.mp4) |
| C17 | 17_2azQ1b91cZZ_1607.mp4 | 20.2 | 2400×1010 | 2.57 | [▶ 播放/下载](videos/17_2azQ1b91cZZ_1607.mp4) |
| C18 | 18_2azQ1b91cZZ_159.mp4 | 23.5 | 2400×1010 | 3.30 | [▶ 播放/下载](videos/18_2azQ1b91cZZ_159.mp4) |
| C19 | 19_2azQ1b91cZZ_178.mp4 | 21.5 | 2400×1010 | 2.86 | [▶ 播放/下载](videos/19_2azQ1b91cZZ_178.mp4) |
| C20 | 20_2azQ1b91cZZ_833.mp4 | 27.2 | 2400×1010 | 3.62 | [▶ 播放/下载](videos/20_2azQ1b91cZZ_833.mp4) |
| C21 | 21_2azQ1b91cZZ_1381.mp4 | 29.2 | 2400×1010 | 3.68 | [▶ 播放/下载](videos/21_2azQ1b91cZZ_1381.mp4) |
| C22 | 22_8194nk5LbLH_1211.mp4 | 17.5 | 2400×1010 | 2.44 | [▶ 播放/下载](videos/22_8194nk5LbLH_1211.mp4) |
| C23 | 23_8194nk5LbLH_400.mp4 | 17.0 | 2400×1010 | 2.52 | [▶ 播放/下载](videos/23_8194nk5LbLH_400.mp4) |
| C24 | 24_8194nk5LbLH_730.mp4 | 29.0 | 2400×1010 | 4.74 | [▶ 播放/下载](videos/24_8194nk5LbLH_730.mp4) |
| C25 | 25_EU6Fwq7SyZv_426.mp4 | 19.5 | 2400×1010 | 3.10 | [▶ 播放/下载](videos/25_EU6Fwq7SyZv_426.mp4) |
| C26 | 26_EU6Fwq7SyZv_502.mp4 | 17.0 | 2400×1010 | 2.77 | [▶ 播放/下载](videos/26_EU6Fwq7SyZv_502.mp4) |
| C27 | 27_EU6Fwq7SyZv_971.mp4 | 20.7 | 2400×1010 | 4.02 | [▶ 播放/下载](videos/27_EU6Fwq7SyZv_971.mp4) |
| C28 | 28_QUCTc6BB5sX_334.mp4 | 28.8 | 2400×1010 | 3.54 | [▶ 播放/下载](videos/28_QUCTc6BB5sX_334.mp4) |
| C29 | 29_QUCTc6BB5sX_1141.mp4 | 19.3 | 2400×1010 | 2.17 | [▶ 播放/下载](videos/29_QUCTc6BB5sX_1141.mp4) |
| C30 | 30_QUCTc6BB5sX_607.mp4 | 24.8 | 2400×1010 | 3.31 | [▶ 播放/下载](videos/30_QUCTc6BB5sX_607.mp4) |
| C31 | 31_QUCTc6BB5sX_568.mp4 | 30.3 | 2400×1010 | 3.38 | [▶ 播放/下载](videos/31_QUCTc6BB5sX_568.mp4) |
| C32 | 32_QUCTc6BB5sX_538.mp4 | 17.8 | 2400×1010 | 2.01 | [▶ 播放/下载](videos/32_QUCTc6BB5sX_538.mp4) |
| C33 | 33_QUCTc6BB5sX_176.mp4 | 26.5 | 2400×1010 | 2.81 | [▶ 播放/下载](videos/33_QUCTc6BB5sX_176.mp4) |
| C34 | 34_QUCTc6BB5sX_97.mp4 | 22.3 | 2400×1010 | 3.00 | [▶ 播放/下载](videos/34_QUCTc6BB5sX_97.mp4) |
| C35 | 35_QUCTc6BB5sX_1717.mp4 | 34.0 | 2400×1010 | 4.61 | [▶ 播放/下载](videos/35_QUCTc6BB5sX_1717.mp4) |
| C36 | 36_QUCTc6BB5sX_1228.mp4 | 25.0 | 2400×1010 | 2.91 | [▶ 播放/下载](videos/36_QUCTc6BB5sX_1228.mp4) |

</details>

> 视频为视觉语言导航智能体交互界面的录屏（左侧第一视角 RGB 与 HUD，右侧俯视地图、候选路点与参考轨迹，底部为英文指令）。
> 版权归原数据集与平台权利人所有，仅用于课程学习与演示。

---

## 🖼️ 图示

| 图 1 总体流程 | 图 2 热图与峰值 |
|---|---|
| [<img src="images/figures/fig1.png" width="640">](images/figures/fig1.png) | [<img src="images/figures/fig2.png" width="640">](images/figures/fig2.png) |
| 图 1　方法总体流程（步骤一–六） | 图 2　120×12 热图、NMS 峰值与七元组 |

| 图 3 决策接口 | 图 4 数据与标注 |
|---|---|
| [<img src="images/figures/fig3.png" width="640">](images/figures/fig3.png) | [<img src="images/figures/fig4.png" width="640">](images/figures/fig4.png) |
| 图 3　结构化闭集决策接口 | 图 4　数据组织与 A* 标注流程 |

| 图 5 结果汇总 | 图 6 真实数据整理 |
|---|---|
| [<img src="images/figures/fig5.png" width="640">](images/figures/fig5.png) | [<img src="images/figures/fig6.png" width="640">](images/figures/fig6.png) |
| 图 5　主结果、消融与决策时延 | 图 6　关键帧整理与候选覆盖诊断 |

<details>
<summary><b>更多关键帧（36 张，点击展开）</b></summary>

| | | | |
|---|---|---|---|
| [<img src="images/keyframes/C01.jpg" width="300">](images/keyframes/C01.jpg) | [<img src="images/keyframes/C05.jpg" width="300">](images/keyframes/C05.jpg) | [<img src="images/keyframes/C09.jpg" width="300">](images/keyframes/C09.jpg) | [<img src="images/keyframes/C13.jpg" width="300">](images/keyframes/C13.jpg) |
| [<img src="images/keyframes/C17.jpg" width="300">](images/keyframes/C17.jpg) | [<img src="images/keyframes/C21.jpg" width="300">](images/keyframes/C21.jpg) | [<img src="images/keyframes/C25.jpg" width="300">](images/keyframes/C25.jpg) | [<img src="images/keyframes/C29.jpg" width="300">](images/keyframes/C29.jpg) |
| [<img src="images/keyframes/C33.jpg" width="300">](images/keyframes/C33.jpg) | [<img src="images/keyframes/C36.jpg" width="300">](images/keyframes/C36.jpg) | [<img src="images/keyframes/C02.jpg" width="300">](images/keyframes/C02.jpg) | [<img src="images/keyframes/C03.jpg" width="300">](images/keyframes/C03.jpg) |

其余关键帧见 [`images/keyframes/`](images/keyframes/)。

</details>

---

## 🔬 方法概述

本方法把连续视觉语言导航解耦为**几何提议**与**结构化闭集决策**两条支路：

1. **几何提议（CWP，冻结）**：在决策位姿采集 12 个 FoV-90° 重叠视角，输出 120×12 距离–方位热图，
   非极大值抑制保留至多 5 个峰值。距离映射为

   $$d_k=(k+1)\Delta d,\quad k=0,1,\ldots,11,\quad \Delta d=0.25\ \mathrm{m}$$

2. **闭集组织**：峰值按分数截断至 ≤15 个，加入 stop 构成 16 个符号闭集，按原索引排序，注入唯一技能提示（select / recover / stop-check）。
3. **Jev 决策**：单次前向联合回答"当前条款是否完成"与"下一路点"，

   $$p_i=\frac{\exp(s_i)}{\sum_{j\in\mathcal{O}}\exp(s_j)},\qquad s_i=\mathbf{w}^{\top}\varphi(\mathbf{x},o_i)$$

4. **条款门控**：确定性检查拒绝提前完成/停止，转为保持（hold），记录拒停（rejected-stop）。
5. **限幅执行**：整圈转向 + 至多 4 个 0.25 m 前进（约 1 m）后重规划：

   $$N_{\mathrm{turn}}=\mathrm{round}\left(\frac{\Delta\theta}{15^{\circ}}\right),\qquad N_{\mathrm{fwd}}=\min\left(4,\left\lceil\frac{d}{0.25\ \mathrm{m}}\right\rceil\right)$$

6. **训练侧**：在同一 CWP 峰值图上执行 A* 搜索，用执行器回放校验后生成 hop 级图文对，先 SFT 后 DAPO。

---

## 📊 主要结果

| 方法 | SR / % | SPL / % | NE / m | OS / % | 平均步数 | 成功数/总数 |
|---|---|---|---|---|---|---|
| 本方法（CWP+Jev+门控） | 76.7 | 73.6 | 2.65 | 80.0 | 58.8 | 46/60 |
| CWP-only（最高分峰值贪心） | 6.7 | 1.9 | 9.68 | 15.0 | 403.4 | 4/60 |
| 无门控 | 50.0 | 49.6 | 4.17 | 91.7 | 50.9 | 30/60 |
| 无技能提示切换 | 70.0 | 69.9 | 2.82 | 73.3 | 36.5 | 42/60 |
| 无Jev（随机合法峰值） | 0.0 | 0.0 | 10.27 | 6.7 | 409.6 | 0/60 |
| 无A*标注（测地标签训练） | 1.7 | 1.7 | 9.95 | 1.7 | 233.9 | 1/60 |
| 仅SFT（不跑DAPO） | 71.7 | 68.7 | 3.02 | 71.7 | 51.0 | 43/60 |
| 无1m执行上限 | 75.0 | 67.1 | 2.77 | 86.7 | 75.6 | 45/60 |

> 评测协议：val-unseen 60 个情节，动作空间 stop / 前进 0.25 m / 转 15°，单情节 ≤500 步，成功半径 3 m。
> 本结果为课程级等价复现（PolarNav-Sim + Jev-Lite），绝对数值不宜与原 4B 系统直接比较。

---

## 📦 仓库中的其他内容

本仓库原有的工程代码与文档保持不变，可继续使用：

- [USAGE.md](USAGE.md)：项目使用说明；
- [RL_PIPELINE.md](RL_PIPELINE.md)：强化学习流水线说明；
- src/、configs/、scripts/、skills/、	ests/：原有源码、配置、脚本、技能与测试。

本次新增的课程报告、演示视频与复现代码分别位于 docs/、ideos/、images/ 与 code/。

## 🗂️ 仓库结构

`
AgentDecision/
├── README.md                    # 本页
├── docs/                        # 【新增】课程报告（Word / PDF）
├── videos/                      # 【新增】36 段交互录屏演示（mp4）
├── images/                      # 【新增】banner、图 1–图 6、36 张关键帧
├── code/                        # 【新增】核心算法程序（Python 3.12，仅 numpy/pandas）
│   ├── navchoice/               # 仿真、CWP、Jev、门控、执行器、A*、训练、评测
│   ├── scripts/                 # 数据生成 / 训练 / 评测 / 一键复现
│   ├── requirements.txt
│   └── README.md
├── src/                         # 【原有】源码
├── configs/                     # 【原有】配置
├── scripts/                     # 【原有】脚本
├── skills/                      # 【原有】技能
├── tests/                       # 【原有】测试
├── RL_PIPELINE.md               # 【原有】强化学习流水线说明
├── USAGE.md                     # 【原有】使用说明
├── LICENSE                      # 【原有】
└── .gitignore / .gitattributes  # 【新增】
`

```
AgentDecision/
├── README.md
├── docs/                        # 课程报告（Word / PDF）
├── videos/                      # 36 段交互录屏演示（mp4）
├── images/
│   ├── banner.png
│   ├── figures/                 # 图 1 – 图 6
│   └── keyframes/               # 36 段关键帧（首帧）
├── code/                        # 核心算法程序（Python 3.12，仅 numpy/pandas）
│   ├── navchoice/               # 仿真、CWP、Jev、门控、执行器、A*、训练、评测
│   ├── scripts/                 # 数据生成 / 训练 / 评测 / 一键复现
│   ├── requirements.txt
│   └── README.md
├── LICENSE
├── .gitignore
└── .gitattributes
```

---

## 🚀 快速开始（算法程序）

```bash
cd code
pip install -r requirements.txt
python -m navchoice.selfcheck      # 74 项自检
python scripts/run_all.py          # 复现全部实验表（约 80 s，CPU）
```

详细说明见 [`code/README.md`](code/README.md)。

---

## 📚 引用

```bibtex
@techreport{yin2026cwpjev,
  author      = {尹鑫},
  title       = {一种几何提议与结构化闭集决策解耦的连续视觉语言导航方法及系统},
  institution = {哈尔滨工业大学 航天学院},
  year        = {2026},
  note        = {课程：数据分析与特征提取（模拟专利撰写），指导教师：张淼}
}
```

## ⚖️ 许可

- `docs/`、`images/`、报告内容：CC BY 4.0；
- `code/`：MIT；
- `videos/`：仅用于课程学习与演示，画面中第三方场景影像版权归原权利人所有。

## 🙏 致谢

感谢课程指导教师张淼老师；方法上参考了 VLN-CE、Discrete-Continuous-VLN（CWP）、Habitat、DAPO 等公开工作。
