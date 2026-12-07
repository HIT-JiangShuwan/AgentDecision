"""数据集构造：场景/情节落盘、A* 标注与 hop 图文对生成。

数据流（与契约一致）::

    24 场景 -> 情节采样（起点/目标/条款指令）
            -> A* 在同一张 CWP 峰值图上搜索并回放校验
            -> hop 图文对（front_rgb_feat, state, criteria[], label ∈ {0..4, stop}）
            -> processed/sim/hop_pairs_train.jsonl

另生成：
* ``episodes_train.jsonl``（300 情节，含 A* 路径与统计）；
* ``episodes_val_unseen.jsonl``（60 情节，训练阶段绝不使用）；
* ``val_seen_pairs``（6 个同分布验证场景的标注对，仅用于 SFT 早停，避免污染 val-unseen）；
* ``geodesic_label_pairs``（消融用：用直线/测地标签替代 A* 峰值图标签）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .astar import AStarResult, PeakCache, astar_label
from .config import Config
from .cwp import Peak, landmark_sight, propose_peaks
from .env import Observation
from .episodes import Episode, sample_episode, sample_episodes
from .geometry import cast_panorama, wrap_deg
from .jev import AgentState, make_context
from .render import front_rgb_feature
from .scenes import Scene, build_all_scenes
from .skills import parse_instruction


def build_scenes_and_episodes(
    cfg: Config, verbose: bool = False
) -> tuple[list[Scene], list[Episode], list[Episode], list[Episode]]:
    """构造场景与三类情节（train / val_seen / val_unseen）。"""
    scenes = build_all_scenes(cfg)
    train = sample_episodes(scenes, "train", cfg.data.n_train_episodes, cfg, seed_offset=11)
    val_seen = sample_episodes(scenes, "val_seen", cfg.data.n_val_seen_episodes, cfg,
                               seed_offset=29)
    val_unseen = sample_episodes(scenes, "val_unseen", cfg.data.n_val_unseen_episodes, cfg,
                                 seed_offset=47)
    if verbose:
        print(f"  scenes={len(scenes)} train_ep={len(train)} val_seen_ep={len(val_seen)} "
              f"val_unseen_ep={len(val_unseen)}")
    return scenes, train, val_seen, val_unseen


def _pano_obs(
    scene: Scene, pose: tuple[float, float, float], cfg: Config
) -> Observation:
    """由位姿重新渲染一次观测（360° 全景 + 前视 16 维特征）。"""
    pano_d, pano_c = cast_panorama(
        scene.occ, scene.sem, pose[0], pose[1], pose[2], scene.res,
        n_rays=cfg.render.n_pano_rays, max_range=cfg.render.max_range,
        step=cfg.render.ray_step,
    )
    feat = front_rgb_feature(pano_d, pano_c, cfg.render)
    return Observation(pose=pose, pano_depth=pano_d, pano_cls=pano_c, front_feat=feat)


def _clause_state(
    poses: list[tuple[float, float, float]], ep: Episode, cfg: Config
) -> tuple[list[int], list[int], list[int]]:
    """根据路径进度计算每个路径点的条款索引、“条款是否完成”标签与完成位置索引。"""
    info = parse_instruction(ep.instruction)
    n = len(poses)
    last = max(info.n_clauses - 1, 0)
    xy = np.asarray([(p[0], p[1]) for p in poses])
    comp: list[int] = []
    for i in range(last):
        cp = np.asarray(ep.clause_points[i])
        d = np.linalg.norm(xy - cp[None, :], axis=1)
        inside = np.where(d <= cfg.episode.clause_visit_radius)[0]
        comp.append(int(inside[0]) if inside.size > 0 else n - 1)
    clause_idx = []
    done_labels = []
    for k in range(n):
        # 只有“完成位置严格早于当前位置”的条款才已推进；在完成位置本身仍属当前条款
        ci = 0
        for i in range(last):
            if comp[i] < k:
                ci = i + 1
        clause_idx.append(ci)
        cp = np.asarray(ep.clause_points[min(ci, len(ep.clause_points) - 1)])
        dist_c = float(np.hypot(poses[k][0] - cp[0], poses[k][1] - cp[1]))
        done_labels.append(int(dist_c <= cfg.episode.clause_visit_radius))
    return clause_idx, done_labels, comp


def _match_peak(peaks: list[Peak], target: Peak) -> int | None:
    """在候选峰列表中匹配 A* 步（方位/距离容差内），返回选项索引。"""
    if not peaks:
        return None
    best_idx = None
    best_cost = 1e9
    for p in peaks:
        dh = abs(float(wrap_deg(p.heading_deg - target.heading_deg)))
        dd = abs(p.distance - target.distance)
        cost = dh / 15.0 + dd / 0.25
        if cost < best_cost:
            best_cost = cost
            best_idx = p.idx
    if best_cost <= 1.2:
        return int(best_idx)
    return None


def _pair_record(
    scene: Scene,
    ep: Episode,
    pose: tuple[float, float, float],
    clause_idx: int,
    done_label: int,
    peaks: list[Peak],
    label: int,
    label_type: str,
    cfg: Config,
    obs: Observation | None = None,
    done_valid: int = 1,
) -> dict[str, Any]:
    """构造一条 hop 图文对记录（特征在训练时可由原始字段重建）。"""
    info = parse_instruction(ep.instruction)
    dist_clause = 99.0
    if 0 <= clause_idx < len(ep.clause_points):
        cp = ep.clause_points[clause_idx]
        dist_clause = float(np.hypot(pose[0] - cp[0], pose[1] - cp[1]))
    dist_goal = float(np.hypot(pose[0] - ep.goal_xy[0], pose[1] - ep.goal_xy[1]))
    return {
        "pair_id": f"{ep.episode_id}_c{clause_idx}_y{int(round(pose[0] * 10))}_{int(round(pose[1] * 10))}",
        "episode_id": ep.episode_id,
        "scene_id": int(scene.scene_id),
        "split": ep.split,
        "instruction": ep.instruction,
        "pose": [round(float(pose[0]), 3), round(float(pose[1]), 3),
                 round(float(np.degrees(pose[2])), 2)],
        "clause_idx": int(clause_idx),
        "n_clauses": int(info.n_clauses),
        "skill": "select",
        "candidates": [p.to_dict() for p in peaks],
        "label": int(label),
        "label_type": label_type,
        "done_label": int(done_label),
        "done_valid": int(done_valid),
        "criteria": {
            "dist_to_clause_m": round(dist_clause, 3),
            "dist_to_goal_m": round(dist_goal, 3),
            "ne_bin": int(dist_goal / 0.25),
        },
    }


def label_astar_episode(
    scene: Scene, ep: Episode, res: AStarResult, cfg: Config
) -> list[dict[str, Any]]:
    """把一条 A* 标注路径转换为若干 hop 图文对（每条轨迹 ≤8 对）。"""
    poses = res.poses
    hops = res.hops
    if len(poses) < 2 or not hops:
        return []
    info = parse_instruction(ep.instruction)
    last = max(info.n_clauses - 1, 0)
    clause_idx, done_labels, comp = _clause_state(poses, ep, cfg)
    n = len(poses)
    info_cls = list(ep.clause_classes)
    # 采样状态：均匀分布 + 各条款完成位置及其邻域 + 目标附近首个位置 + 终点
    cand: set[int] = set(int(v) for v in np.linspace(0, n - 1, 6))
    for j in comp:
        cand.add(j)
        cand.add(max(j - 1, 0))
        cand.add(min(j + 1, n - 1))
    cand.add(n - 1)
    goal_idx = None
    for k in range(n):
        if np.hypot(poses[k][0] - ep.goal_xy[0], poses[k][1] - ep.goal_xy[1]) <= cfg.episode.clause_visit_radius:
            goal_idx = k
            break
    if goal_idx is not None:
        cand.add(goal_idx)
        cand.add(min(goal_idx + 1, n - 1))
        cand.add(max(goal_idx - 1, 0))
    states = sorted(cand)
    max_states = cfg.data.max_states_per_traj
    if len(states) > max_states:
        pick = np.linspace(0, len(states) - 1, max_states).astype(int)
        states = [states[int(i)] for i in pick]
    out: list[dict[str, Any]] = []
    for k in states:
        pose = poses[k]
        ci = clause_idx[k]
        obs = _pano_obs(scene, pose, cfg)
        peaks, _, pano_d, pano_c = propose_peaks(
            scene, pose[0], pose[1], pose[2], cfg, pano=(obs.pano_depth, obs.pano_cls)
        )
        if not peaks:
            continue
        label: int | None = None
        label_type = ""
        if ci >= last and done_labels[k] == 1:
            label = len(peaks)  # stop 选项
            label_type = "stop"
        elif k < len(hops):
            matched = _match_peak(peaks, hops[k].peak)
            if matched is not None:
                label = matched
                label_type = "waypoint"
        if label is None:
            continue
        done_valid = 1
        if done_labels[k] == 1:
            # 完成标签但地标不可见且距离不近：视为“歧义正例”，不参与完成分类头训练
            cur_cls = info_cls[ci] if ci < len(info_cls) else -1
            cur_idx = cur_cls - 2 if cur_cls >= 2 else -1
            vis_all, dist_all, _ = landmark_sight(obs.pano_depth, obs.pano_cls)
            cp = ep.clause_points[min(ci, len(ep.clause_points) - 1)]
            dist_cp = float(np.hypot(pose[0] - cp[0], pose[1] - cp[1]))
            visible = cur_idx >= 0 and vis_all[cur_idx] > 0.5
            done_valid = int(visible or dist_cp <= 1.2)
        out.append(
            _pair_record(scene, ep, pose, ci, done_labels[k], peaks, label, label_type, cfg,
                         obs, done_valid=done_valid)
        )
    return out


def label_geodesic_episode(
    scene: Scene, ep: Episode, cfg: Config
) -> list[dict[str, Any]]:
    """消融用标注：用参考测地路径（而非峰值图 A*）生成“直线/测地标签”。

    对参考路径上的位姿，把“前方约 2 m 的测地路径点”作为回归目标，取世界坐标最近
    的 CWP 峰值作为标签（容差 1.2 m）。标签不保证在峰值图上可执行，正是该消融组
    要检验的“标签-推理不一致”问题。
    """
    path = ep.ref_path
    n = path.shape[0]
    if n < 20:
        return []
    info = parse_instruction(ep.instruction)
    last = max(info.n_clauses - 1, 0)
    n_pick = min(cfg.data.max_states_per_traj, n)
    idxs = np.unique(np.linspace(2, n - 4, n_pick).astype(int))
    poses = []
    for j in idxs:
        a = path[max(0, j - 2)]
        b = path[min(n - 1, j + 2)]
        heading = float(np.arctan2(b[1] - a[1], b[0] - a[0]))
        poses.append((float(path[j, 0]), float(path[j, 1]), heading))
    clause_idx, done_labels, _ = _clause_state(poses, ep, cfg)
    out: list[dict[str, Any]] = []
    for t, pose in enumerate(poses):
        obs = _pano_obs(scene, pose, cfg)
        peaks, _, _, _ = propose_peaks(
            scene, pose[0], pose[1], pose[2], cfg, pano=(obs.pano_depth, obs.pano_cls)
        )
        if not peaks:
            continue
        # 前方约 2.0 m 的测地路径点
        ahead_d = np.linalg.norm(path - np.asarray([pose[0], pose[1]])[None, :], axis=1)
        cand = np.where((ahead_d >= 1.6) & (ahead_d <= 2.6))[0]
        label: int | None = None
        label_type = ""
        if clause_idx[t] >= last and done_labels[t] == 1:
            label = len(peaks)
            label_type = "stop"
        elif cand.size > 0:
            target = path[int(cand[np.argmin(ahead_d[cand])])]
            best, best_d = None, 1e9
            for p in peaks:
                d = float(np.hypot(p.world_xy[0] - target[0], p.world_xy[1] - target[1]))
                if d < best_d:
                    best_d = d
                    best = p.idx
            if best_d <= 1.2:
                label = int(best)
                label_type = "geodesic"
        if label is None:
            continue
        out.append(
            _pair_record(scene, ep, pose, clause_idx[t], done_labels[t], peaks, label,
                         label_type, cfg, obs, done_valid=1)
        )
    return out


def make_labeled_episodes(
    scenes: list[Scene],
    cfg: Config,
    split: str,
    n_target: int,
    seed_offset: int,
    max_tries: int | None = None,
    verbose: bool = False,
) -> tuple[list[Episode], list[dict[str, Any]], list[dict[str, Any]]]:
    """采样并 A* 标注指定划分的情节；返回 ``(情节, hop 对, 测地标签对)``。"""
    pool = [s for s in scenes if s.split == split]
    scene_by_id = {s.scene_id: s for s in scenes}
    rng = np.random.default_rng(cfg.seed + 31_001 + seed_offset)
    episodes: list[Episode] = []
    pairs: list[dict[str, Any]] = []
    geo_pairs: list[dict[str, Any]] = []
    tries = 0
    max_tries = max_tries or n_target * 5
    ep_idx = 0
    while len(episodes) < n_target and tries < max_tries:
        scene = pool[len(episodes) % len(pool)]
        ep = sample_episode(scene, ep_idx, rng, cfg, split)
        ep_idx += 1
        tries += 1
        if ep is None:
            continue
        cache = PeakCache(scene, cfg)
        res = astar_label(scene, ep.start, ep.goal_xy, cfg, cache)
        if not res.valid:
            if verbose:
                print(f"    A* 失败 {ep.episode_id}: {res.message}")
            continue
        ep_pairs = label_astar_episode(scene, ep, res, cfg)
        if len(ep_pairs) < 4:
            continue
        ep.n_hops = res.n_hops
        ep.astar_cost_steps = res.cost_steps
        ep.astar_path = [[float(p[0]), float(p[1]), float(p[2])] for p in res.poses]
        ep.n_hop_pairs = len(ep_pairs)
        episodes.append(ep)
        pairs.extend(ep_pairs)
        geo_pairs.extend(label_geodesic_episode(scene, ep, cfg))
    if verbose:
        print(f"  {split}: episodes={len(episodes)} pairs={len(pairs)} geo_pairs={len(geo_pairs)} "
              f"tries={tries}")
    return episodes, pairs, geo_pairs


def write_episodes_jsonl(episodes: list[Episode], path: str | Path) -> None:
    """把情节写入 JSONL（UTF-8）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")


def read_episodes_jsonl(path: str | Path) -> list[Episode]:
    """读取情节 JSONL。"""
    out: list[Episode] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(Episode.from_dict(json.loads(line)))
    return out


def write_pairs_jsonl(pairs: list[dict[str, Any]], path: str | Path) -> None:
    """把 hop 图文对写入 JSONL。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")


def read_pairs_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读取 hop 图文对 JSONL。"""
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_scenes_json(scenes: list[Scene], path: str | Path) -> None:
    """写出场景元数据 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_scenes": len(scenes),
        "res": scenes[0].res if scenes else 0.1,
        "splits": {
            "train": [s.scene_id for s in scenes if s.split == "train"],
            "val_seen": [s.scene_id for s in scenes if s.split == "val_seen"],
            "val_unseen": [s.scene_id for s in scenes if s.split == "val_unseen"],
        },
        "scenes": [s.to_dict() for s in scenes],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def load_scenes_from_json(path: str | Path) -> list[Scene]:
    """从 JSON 恢复场景（栅格由 seed 重建，保证可复现）。"""
    from .config import default_config

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg = default_config()
    rebuilt = build_all_scenes(cfg)
    by_id = {s.scene_id: s for s in rebuilt}
    return [by_id[s["scene_id"]] for s in payload["scenes"]]


def peak_from_dict(d: dict[str, Any]) -> Peak:
    """由 JSON 字典恢复峰值对象（训练时重建选项特征）。"""
    return Peak(
        idx=int(d["idx"]),
        distance=float(d["distance"]),
        heading_deg=float(d["heading_deg"]),
        fwd=float(d["fwd"]),
        left=float(d["left"]),
        score=float(d["score"]),
        view_idx=int(d["view_idx"]),
        az_bin=int(d.get("az_bin", 0)),
        dist_bin=int(d.get("dist_bin", 0)),
        world_xy=(float(d["world_x"]), float(d["world_y"])),
    )


def build_train_pairs(
    pairs: list[dict[str, Any]],
    scenes: list[Scene],
    cfg: Config,
) -> list[Any]:
    """把 hop 图文对记录重建为训练样本（选项特征 + 标签 + 完成标签）。"""
    from .jev import build_done_vector, build_option_matrix, make_context
    from .train_loop import TrainPair

    scene_by_id = {s.scene_id: s for s in scenes}
    out: list[Any] = []
    for pair in pairs:
        scene = scene_by_id.get(int(pair["scene_id"]))
        if scene is None:
            continue
        pose = (
            float(pair["pose"][0]),
            float(pair["pose"][1]),
            float(np.radians(pair["pose"][2])),
        )
        obs = _pano_obs(scene, pose, cfg)
        peaks = [peak_from_dict(d) for d in pair["candidates"]]
        info = parse_instruction(pair["instruction"])
        state = AgentState(clause_idx=int(pair["clause_idx"]))
        ctx = make_context(
            info, state, obs, scene.width_m, scene.height_m, str(pair.get("skill", "select"))
        )
        opt_mat = build_option_matrix(ctx, peaks, cfg)
        done_vec = build_done_vector(ctx, peaks)
        out.append(
            TrainPair(
                opt_mat=opt_mat,
                label=int(pair["label"]),
                done_vec=done_vec,
                done_label=int(pair.get("done_label", 0)),
                done_valid=bool(pair.get("done_valid", 1)),
            )
        )
    return out
