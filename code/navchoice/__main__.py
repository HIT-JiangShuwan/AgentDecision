"""``python -m navchoice``：最小可运行演示（场景 → 渲染 → CWP → Jev 闭环）。

演示内容：

1. 生成 24 个 PolarNav-Sim 场景，取 1 个场景渲染 12 视角 RGB-D 与全景深度；
2. 打印该位姿的 CWP 热图与 ≤5 个峰值（七元组字段）；
3. 若已运行过 ``scripts/run_all.py``，加载训练好的 Jev-Lite 模型，在 val-unseen
   一条情节上跑完整闭环并打印 SR/NE/步数/决策数；否则用零权重模型演示接口。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .config import default_config, project_dirs
from .cwp import propose_peaks
from .env import Observation
from .episodes import sample_episodes
from .jev import DONE_FEATURE_DIM, JevLiteModel, OPTION_FEATURE_DIM, make_context
from .policies import run_episode
from .render import front_rgb_feature, render_views
from .scenes import build_all_scenes
from .skills import parse_instruction


def main() -> int:
    """运行演示并返回退出码。"""
    cfg = default_config()
    dirs = project_dirs()
    print("=" * 66)
    print("PolarNav-Sim 演示（CWP 候选路点 + Jev 结构化闭集决策）")
    print("=" * 66)
    scenes = build_all_scenes(cfg)
    scene = scenes[0]
    x, y = scene.spawn_cells[scene.spawn_cells.shape[0] // 2]
    pose = (float(x), float(y), 0.0)
    rgb, depth = render_views(scene, pose[0], pose[1], pose[2], cfg.render)
    print(f"场景 {scene.scene_id}: {scene.width_m:.0f}×{scene.height_m:.0f} m，"
          f"房间 {len(scene.rooms)} 个，地标 {len(scene.landmarks)} 个")
    print(f"位姿 ({pose[0]:.2f}, {pose[1]:.2f}, 0°)，12 视角 RGB {rgb.shape}，"
          f"深度 {depth.shape}")

    peaks, heat, pano_d, pano_c = propose_peaks(scene, pose[0], pose[1], pose[2], cfg)
    print(f"热图 {heat.shape}，峰值 {len(peaks)} 个：")
    for p in peaks:
        print(f"  idx={p.idx} d={p.distance:.2f}m h={p.heading_deg:+.0f}° "
              f"fwd={p.fwd:+.2f} left={p.left:+.2f} s={p.score:.2f} v={p.view_idx}")

    episode = None
    data_path = dirs["sim"] / "episodes_val_unseen.jsonl"
    if data_path.exists():
        from .dataset import read_episodes_jsonl

        episodes = read_episodes_jsonl(data_path)
        if episodes:
            episode = episodes[0]
            print(f"指令：{episode.instruction}")
    if episode is None:
        episodes = sample_episodes(scenes, "val_unseen", 1, cfg, seed_offset=47)
        episode = episodes[0]
        print(f"（未找到数据集，使用临时采样情节）指令：{episode.instruction}")

    model_path = dirs["engine"] / "model_dapo.npz"
    if model_path.exists():
        model = JevLiteModel.load(model_path)
        source = f"已加载训练模型 {model_path}（{model.n_params} 参数，完成阈值 "
        source += f"{model.done_threshold:.2f}）"
    else:
        model = JevLiteModel(w_opt=np.zeros(OPTION_FEATURE_DIM),
                             w_done=np.zeros(DONE_FEATURE_DIM))
        source = "未找到训练模型，使用零权重模型演示接口（请先运行 scripts/run_all.py）"
    print(source)
    info = parse_instruction(episode.instruction)
    obs = Observation(
        pose=pose, pano_depth=pano_d, pano_cls=pano_c,
        front_feat=front_rgb_feature(pano_d, pano_c, cfg.render),
    )
    from .jev import AgentState

    ctx = make_context(info, AgentState(), obs, scene.width_m, scene.height_m, "select")
    print(f"状态：条款 0/{info.n_clauses}，目标地标类别 {info.goal_class}，"
          f"前视特征 {ctx.front_feat.shape[0]} 维")
    scene_by_id = {s.scene_id: s for s in scenes}
    result = run_episode(scene_by_id[episode.scene_id], episode, cfg, model, "full",
                         seed=cfg.seed + 991)
    print(f"闭环演示：success={result.success} NE={result.ne:.2f} m "
          f"步数={result.env_steps} 决策={result.decisions} "
          f"hold={result.holds} rejected-stop={result.rejected_stops}")
    print("-" * 66)
    print("更多命令（在 02_程序 目录下运行）：")
    print("  python -m navchoice.selfcheck       # 74 项自检断言")
    print("  python scripts/run_all.py           # 一键复现全部表格（≤5 min）")
    print("  python scripts/run_all.py --quick   # 快速验证（≤2 min）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
