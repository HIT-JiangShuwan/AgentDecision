"""全局配置：随机种子、目录路径与全部超参数（dataclass）。

本模块只保存不可变配置，不保存运行期状态。所有脚本通过 :func:`default_config`
取得统一的超参数集合，从而保证实验可复现。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: 全局随机种子（契约要求固定）
SEED: int = 20261207


def project_dirs() -> dict[str, Path]:
    """解析项目目录结构。

    正常目录布局为 ``工作区/提交材料/02_程序/navchoice/config.py``；
    若程序目录被单独拷贝运行，则退化为程序目录内部的 ``data`` 子目录。
    """
    prog_dir = Path(__file__).resolve().parents[1]
    if prog_dir.name == "02_程序":
        submit_dir = prog_dir.parent
        ws_dir = submit_dir.parent if submit_dir.name == "提交材料" else submit_dir
    else:  # 独立运行的兜底路径
        submit_dir = prog_dir
        ws_dir = prog_dir
    data_dir = submit_dir / "03_数据"
    return {
        "prog": prog_dir,
        "submit": submit_dir,
        "workspace": ws_dir,
        "data": data_dir,
        "tables": data_dir / "tables",
        "sim": data_dir / "processed" / "sim",
        "engine": ws_dir / "_work" / "engine",
    }


def ensure_dirs() -> dict[str, Path]:
    """创建输出目录并返回目录字典。"""
    dirs = project_dirs()
    for key in ("tables", "sim", "engine"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    return dirs


@dataclass(frozen=True)
class SceneCfg:
    """2.5D 场景生成参数。"""

    n_scenes: int = 24
    n_train: int = 12
    n_val_seen: int = 6
    n_val_unseen: int = 6
    res: float = 0.10
    width_range: tuple[int, int] = (18, 25)
    height_range: tuple[int, int] = (15, 21)
    corridor_width_range: tuple[float, float] = (1.8, 2.2)
    room_depth_range: tuple[float, float] = (3.2, 4.2)
    opening_width_range: tuple[float, float] = (1.2, 1.7)
    n_obstacles_range: tuple[int, int] = (1, 3)


@dataclass(frozen=True)
class RenderCfg:
    """12 视角 RGB-D 前向渲染参数。"""

    n_pano_rays: int = 360
    max_range: float = 4.0
    ray_step: float = 0.05
    n_views: int = 12
    view_fov_deg: float = 90.0
    view_rgb: int = 224
    view_depth: int = 256
    depth_norm: float = 3.5
    fog_strength: float = 0.60
    front_feat_dim: int = 16


@dataclass(frozen=True)
class CwpCfg:
    """候选路点预测器（CWP）参数。"""

    n_az_bins: int = 120
    n_dist_bins: int = 12
    az_bin_deg: float = 3.0
    dist_step: float = 0.25
    min_dist: float = 0.25
    max_dist: float = 3.0
    max_peaks: int = 5
    clearance_lat: float = 0.35
    clearance_fwd: float = 0.10
    gate_sigma: float = 0.55
    conf_decay: float = 0.45
    fwd_bias: float = 0.08
    fwd_bias_deg: float = 15.0
    noise_sigma: float = 0.03
    drop_worst_prob: float = 0.10
    score_thresh: float = 0.18
    nms_az_rad_deg: float = 6.0
    nms_dist_rad_m: float = 0.5


@dataclass(frozen=True)
class ExecutorCfg:
    """1 m 限幅执行器参数。"""

    turn_step_deg: float = 15.0
    fwd_step_m: float = 0.25
    max_fwd_steps: int = 4
    fail_disp_m: float = 0.15
    max_fail_streak: int = 3
    recovery_turn_deg: float = 90.0
    no_peak_turn_deg: float = 30.0
    max_env_steps: int = 500
    max_decisions: int = 160


@dataclass(frozen=True)
class JevCfg:
    """结构化闭集决策器（Jev-Lite）参数。"""

    n_landmarks: int = 8
    n_directions: int = 6
    state_hash_dim: int = 64
    n_history: int = 4
    n_views: int = 12
    front_feat_dim: int = 16
    ground_window_deg: float = 7.5
    lr_sft: float = 3e-2
    lr_dapo: float = 1e-2
    batch_size: int = 64
    max_epochs: int = 30
    early_stop_patience: int = 5
    l2: float = 1e-3
    dapo_group: int = 8
    dapo_rounds: int = 40
    dapo_clip: float = 0.2
    reward_success: float = 1.0
    reward_spl: float = 0.5
    reward_eff: float = 0.05
    param_limit: int = 3000
    done_pos_weight: float = 2.0


@dataclass(frozen=True)
class AstarCfg:
    """峰值图 A* 标注参数。"""

    max_expansions: int = 680
    max_children_keep: int = 3
    cache_size: int = 2000
    pos_quant_m: float = 0.25
    theta_quant_deg: float = 15.0
    goal_band_m: float = 1.5
    heur_scale: float = 1.0


@dataclass(frozen=True)
class EpisodeCfg:
    """情节（episode）采样与指令生成参数。"""

    success_radius: float = 3.0
    min_route_m: float = 8.0
    max_route_m: float = 26.0
    max_clauses: int = 4
    min_clauses: int = 2
    clause_visit_radius: float = 1.8
    start_forward_clear: float = 3.0
    instruction_chars: int = 280


@dataclass(frozen=True)
class DataCfg:
    """数据集 / 训练 / 评测规模。"""

    n_train_episodes: int = 300
    n_val_seen_episodes: int = 30
    n_val_unseen_episodes: int = 60
    max_states_per_traj: int = 8
    n_sample_pairs: int = 200
    n_coverage_poses: int = 500
    coverage_max_per_scene: int = 21
    n_eval_per_scene: int = 10


@dataclass(frozen=True)
class EvalCfg:
    """评测参数。"""

    success_radius: float = 3.0
    n_eval_per_scene: int = 10
    latency_warmup: int = 5


@dataclass(frozen=True)
class Config:
    """总配置。"""

    seed: int = SEED
    scene: SceneCfg = field(default_factory=SceneCfg)
    render: RenderCfg = field(default_factory=RenderCfg)
    cwp: CwpCfg = field(default_factory=CwpCfg)
    executor: ExecutorCfg = field(default_factory=ExecutorCfg)
    jev: JevCfg = field(default_factory=JevCfg)
    astar: AstarCfg = field(default_factory=AstarCfg)
    episode: EpisodeCfg = field(default_factory=EpisodeCfg)
    data: DataCfg = field(default_factory=DataCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)

    def scaled_quick(self) -> "Config":
        """返回缩小规模的配置（``run_all.py --quick`` 使用，≤2 min）。"""
        return Config(
            seed=self.seed,
            scene=self.scene,
            render=self.render,
            cwp=self.cwp,
            executor=self.executor,
            jev=replace_jev(self.jev),
            astar=self.astar,
            episode=self.episode,
            data=replace_data(self.data),
            eval=EvalCfg(success_radius=self.eval.success_radius, n_eval_per_scene=4),
        )


def replace_jev(jev: JevCfg) -> JevCfg:
    """快速模式下的 Jev 训练参数。"""
    return JevCfg(
        n_landmarks=jev.n_landmarks,
        n_directions=jev.n_directions,
        state_hash_dim=jev.state_hash_dim,
        n_history=jev.n_history,
        n_views=jev.n_views,
        front_feat_dim=jev.front_feat_dim,
        ground_window_deg=jev.ground_window_deg,
        lr_sft=jev.lr_sft,
        lr_dapo=jev.lr_dapo,
        batch_size=jev.batch_size,
        max_epochs=8,
        early_stop_patience=2,
        l2=jev.l2,
        dapo_group=4,
        dapo_rounds=6,
        dapo_clip=jev.dapo_clip,
        reward_success=jev.reward_success,
        reward_spl=jev.reward_spl,
        reward_eff=jev.reward_eff,
        param_limit=jev.param_limit,
    )


def replace_data(data: DataCfg) -> DataCfg:
    """快速模式下的数据规模。"""
    return DataCfg(
        n_train_episodes=80,
        n_val_seen_episodes=12,
        n_val_unseen_episodes=24,
        max_states_per_traj=data.max_states_per_traj,
        n_sample_pairs=data.n_sample_pairs,
        n_coverage_poses=120,
        coverage_max_per_scene=6,
        n_eval_per_scene=4,
    )


def default_config() -> Config:
    """返回默认完整配置。"""
    return Config()


def output_dirs(quick: bool = False) -> dict[str, Path]:
    """返回输出目录；``quick=True`` 时把表格与仿真数据写到 ``_work/engine/quick/``。

    这样 ``run_all.py --quick`` 可以完整跑通全流程而不覆盖正式交付的表格与数据。
    """
    dirs = ensure_dirs()
    if not quick:
        return dirs
    base = dirs["engine"] / "quick"
    out = dict(dirs)
    out["engine"] = base
    out["tables"] = base / "tables"
    out["sim"] = base / "sim"
    for key in ("engine", "tables", "sim"):
        out[key].mkdir(parents=True, exist_ok=True)
    return out
