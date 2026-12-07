"""PolarNav-Sim：CWP + Jev 连续视觉语言导航课程级等价复现。

主要模块
--------
* :mod:`navchoice.scenes`   2.5D 场景生成
* :mod:`navchoice.render`   12 视角 RGB-D 前向渲染
* :mod:`navchoice.cwp`      冻结候选路点预测器（120×12 热图 + NMS ≤5 峰值）
* :mod:`navchoice.jev`      结构化闭集决策器（Jev-Lite）
* :mod:`navchoice.gate`     条款门控（hold / rejected-stop）
* :mod:`navchoice.executor` 1 m 限幅执行器
* :mod:`navchoice.astar`    峰值图 A* 标注
* :mod:`navchoice.policies` 系统封装与消融变体
"""

from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
