"""训练循环：SFT 交叉熵 + DAPO 组相对策略梯度（纯 numpy，Adam 优化器）。

* **SFT**：A* 标注数据（状态 + 闭集选项特征 + 标签）上的闭集 softmax 交叉熵，
  同时训练“当前条款是否完成”的二分类头；Adam、lr=3e-2、batch=64、≤30 epoch，
  在 val-seen 情节的 next-hop 准确率上早停（避免污染 val-unseen 评测）。
* **DAPO**：以 episode 为组（组大小 8）采样多条轨迹，奖励
  ``成功 + 0.5×SPL + 0.05×效率``，组内归一化得到相对优势，带比率裁剪（0.2）的
  策略梯度更新选项打分器；每 episode 一次更新、≤40 轮。

曲线（step / CE / 准确率 / reward）由调用方写入 ``engine_train.csv``。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import Config
from .jev import DONE_FEATURE_DIM, OPTION_FEATURE_DIM, JevLiteModel, softmax, sigmoid

#: 学习率等训练超参来自 ``cfg.jev``


@dataclass
class TrainPair:
    """一条监督训练样本（闭集选项特征 + 标签 + 条款完成标签）。"""

    opt_mat: np.ndarray
    label: int
    done_vec: np.ndarray
    done_label: int
    done_valid: bool = True


@dataclass
class EpochLog:
    """一个训练 epoch / DAPO 轮次记录。"""

    step: int
    ce: float
    acc: float
    done_acc: float
    reward: float = 0.0
    split: str = "sft"


class Adam:
    """最小实现的 Adam 优化器。"""

    def __init__(self, shape: tuple[int, ...], lr: float, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.m = np.zeros(shape, dtype=np.float64)
        self.v = np.zeros(shape, dtype=np.float64)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0

    def step(self, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """执行一步更新并返回新参数。"""
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (grad * grad)
        m_hat = self.m / (1.0 - self.beta1**self.t)
        v_hat = self.v / (1.0 - self.beta2**self.t)
        return param - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def _batch_indices(n: int, batch: int, rng: np.random.Generator) -> list[np.ndarray]:
    """打乱并切分 mini-batch。"""
    order = rng.permutation(n)
    return [order[i : i + batch] for i in range(0, n, batch)]


def sft_loss(
    model: JevLiteModel, pairs: list[TrainPair], l2: float
) -> tuple[float, float, float]:
    """计算 SFT 的 CE/准确率/完成分类准确率（不更新参数）。"""
    ce_sum = 0.0
    correct = 0
    done_correct = 0
    n_done = 0
    for p in pairs:
        probs = model.option_probs(p.opt_mat)
        label = int(np.clip(p.label, 0, probs.size - 1))
        ce_sum += -float(np.log(max(probs[label], 1e-12)))
        correct += int(int(np.argmax(probs)) == label)
        if p.done_valid:
            done_p = model.done_prob(p.done_vec)
            done_correct += int((done_p >= model.done_threshold) == bool(p.done_label))
            n_done += 1
    n = max(len(pairs), 1)
    return ce_sum / n, correct / n, done_correct / max(n_done, 1)


def sft_gradients(
    model: JevLiteModel,
    batch: list[TrainPair],
    l2: float,
    cfg_done_pos_weight: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, float, int, int]:
    """计算一个 batch 的梯度（选项打分器 + 条款完成分类器）。"""
    g_opt = np.zeros(OPTION_FEATURE_DIM, dtype=np.float64)
    g_done = np.zeros(DONE_FEATURE_DIM, dtype=np.float64)
    ce_sum = 0.0
    correct = 0
    done_correct = 0
    n_done = 0
    w_done_sum = 0.0
    pos_weight = float(cfg_done_pos_weight)
    b = max(len(batch), 1)
    for p in batch:
        scores = p.opt_mat @ model.w_opt
        probs = softmax(scores)
        label = int(np.clip(p.label, 0, probs.size - 1))
        ce_sum += -float(np.log(max(probs[label], 1e-12)))
        correct += int(int(np.argmax(probs)) == label)
        target = np.zeros_like(probs)
        target[label] = 1.0
        g_opt += p.opt_mat.T @ (probs - target)
        # 条款完成二分类（歧义正例不参与；正例加权缓解类别不平衡）
        if p.done_valid:
            logit = float(p.done_vec @ model.w_done)
            prob = sigmoid(logit)
            w = pos_weight if p.done_label == 1 else 1.0
            done_correct += int((prob >= model.done_threshold) == bool(p.done_label))
            g_done += w * p.done_vec * (prob - float(p.done_label))
            w_done_sum += w
            n_done += 1
    g_opt = g_opt / b + l2 * model.w_opt
    g_done = g_done / max(w_done_sum, 1e-6) + l2 * model.w_done
    return g_opt, g_done, ce_sum / b, correct, done_correct


def sft_train(
    train_pairs: list[TrainPair],
    val_pairs: list[TrainPair],
    cfg: Config,
    seed: int | None = None,
    verbose: bool = False,
) -> tuple[JevLiteModel, list[EpochLog]]:
    """SFT 训练闭集打分器，按 val-seen 的 next-hop 准确率早停。"""
    jc = cfg.jev
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    model = JevLiteModel(
        w_opt=np.zeros(OPTION_FEATURE_DIM, dtype=np.float64),
        w_done=np.zeros(DONE_FEATURE_DIM, dtype=np.float64),
    )
    opt_adam = Adam(model.w_opt.shape, lr=jc.lr_sft)
    done_adam = Adam(model.w_done.shape, lr=jc.lr_sft)
    best_acc = -1.0
    best_w = (model.w_opt.copy(), model.w_done.copy())
    patience = 0
    logs: list[EpochLog] = []
    step = 0
    for epoch in range(1, jc.max_epochs + 1):
        for idx in _batch_indices(len(train_pairs), jc.batch_size, rng):
            batch = [train_pairs[i] for i in idx]
            g_opt, g_done, ce, correct, done_correct = sft_gradients(
                model, batch, jc.l2, cfg_done_pos_weight=jc.done_pos_weight
            )
            model = JevLiteModel(
                w_opt=opt_adam.step(model.w_opt, g_opt),
                w_done=done_adam.step(model.w_done, g_done),
            )
            step += 1
        train_ce, train_acc, train_done_acc = sft_loss(model, train_pairs, jc.l2)
        val_ce, val_acc, val_done_acc = sft_loss(model, val_pairs, jc.l2)
        logs.append(
            EpochLog(step=step, ce=train_ce, acc=train_acc, done_acc=train_done_acc,
                     split="sft_train")
        )
        logs.append(
            EpochLog(step=step, ce=val_ce, acc=val_acc, done_acc=val_done_acc,
                     split="sft_val")
        )
        if verbose:
            print(f"  SFT epoch {epoch:2d} step {step:4d} train_ce={train_ce:.3f} "
                  f"train_acc={train_acc:.3f} val_acc={val_acc:.3f} val_done={val_done_acc:.3f}")
        if val_acc > best_acc + 1e-6:
            best_acc = val_acc
            best_w = (model.w_opt.copy(), model.w_done.copy())
            patience = 0
        else:
            patience += 1
            if patience >= jc.early_stop_patience:
                break
    model = JevLiteModel(w_opt=best_w[0], w_done=best_w[1])
    model.done_threshold = calibrate_done_threshold(model, val_pairs)
    return model, logs


def calibrate_done_threshold(model: JevLiteModel, pairs: list[TrainPair]) -> float:
    """在验证集上校准“条款完成”二分类阈值（最大化平衡准确率）。"""
    scores = np.array([model.done_prob(p.done_vec) for p in pairs if p.done_valid])
    labels = np.array([p.done_label for p in pairs if p.done_valid], dtype=np.int64)
    if scores.size == 0 or labels.min() == labels.max():
        return 0.5
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.20, 0.81, 0.02):
        pred = (scores >= thr).astype(np.int64)
        acc_pos = float((pred[labels == 1] == 1).mean()) if (labels == 1).any() else 0.0
        acc_neg = float((pred[labels == 0] == 0).mean()) if (labels == 0).any() else 0.0
        acc = 0.5 * (acc_pos + acc_neg)
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    return best_thr


@dataclass
class RolloutDecision:
    """DAPO 轨迹中的一次决策（保存选项特征与当时选择的索引）。"""

    opt_mat: np.ndarray
    chosen_idx: int


@dataclass
class Rollout:
    """DAPO 一条轨迹：决策序列 + episode 奖励。"""

    decisions: list[RolloutDecision]
    reward: float
    success: bool
    spl: float


def dapo_train(
    model: JevLiteModel,
    sample_group: Callable[[int, JevLiteModel], list[Rollout]],
    cfg: Config,
    verbose: bool = False,
) -> tuple[JevLiteModel, list[EpochLog]]:
    """DAPO 训练：组相对优势 + 比率裁剪的策略梯度（每 episode 一次更新）。"""
    jc = cfg.jev
    adam = Adam(model.w_opt.shape, lr=jc.lr_dapo)
    logs: list[EpochLog] = []
    step = 0
    best_w = model.w_opt.copy()
    best_reward = -1e9
    for round_idx in range(1, jc.dapo_rounds + 1):
        rollouts = sample_group(round_idx, model)
        if not rollouts:
            continue
        rewards = np.asarray([r.reward for r in rollouts], dtype=np.float64)
        if rewards.size > 1 and rewards.std() > 1e-6:
            advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
        else:
            advantages = rewards - rewards.mean()
        # 第一遍：标准策略梯度（旧策略比率=1）
        g_all = np.zeros(OPTION_FEATURE_DIM, dtype=np.float64)
        for adv, rollout in zip(advantages, rollouts):
            for dec in rollout.decisions:
                probs = softmax(dec.opt_mat @ model.w_opt)
                target = np.zeros_like(probs)
                target[dec.chosen_idx] = 1.0
                g_all += float(adv) * (dec.opt_mat.T @ (probs - target))
        n_dec = sum(len(r.decisions) for r in rollouts)
        if n_dec == 0:
            continue
        g_all /= n_dec
        step += 1
        # 第二遍：比率裁剪（保护项；单次更新时比率≈1）
        candidate = Adam(model.w_opt.shape, lr=jc.lr_dapo)
        candidate.m, candidate.v, candidate.t = adam.m.copy(), adam.v.copy(), adam.t
        w_tmp = candidate.step(model.w_opt, g_all)
        g_clip = np.zeros_like(g_all)
        for adv, rollout in zip(advantages, rollouts):
            for dec in rollout.decisions:
                old_probs = softmax(dec.opt_mat @ model.w_opt)
                new_probs = softmax(dec.opt_mat @ w_tmp)
                ratio = float(new_probs[dec.chosen_idx] / max(old_probs[dec.chosen_idx], 1e-12))
                lower, upper = 1.0 - jc.dapo_clip, 1.0 + jc.dapo_clip
                if (adv > 0 and ratio < upper) or (adv < 0 and ratio > lower):
                    target = np.zeros_like(old_probs)
                    target[dec.chosen_idx] = 1.0
                    g_clip += float(adv) * (dec.opt_mat.T @ (old_probs - target))
        g_clip /= max(n_dec, 1)
        model = JevLiteModel(
            w_opt=adam.step(model.w_opt, g_clip),
            w_done=model.w_done.copy(),
        )
        mean_reward = float(rewards.mean())
        success_rate = float(np.mean([1.0 if r.success else 0.0 for r in rollouts]))
        mean_spl = float(np.mean([r.spl for r in rollouts]))
        logs.append(
            EpochLog(step=step, ce=0.0, acc=success_rate, done_acc=mean_spl,
                     reward=mean_reward, split="dapo")
        )
        if mean_reward > best_reward + 1e-6:
            best_reward = mean_reward
            best_w = model.w_opt.copy()
        if verbose:
            print(f"  DAPO round {round_idx:2d} reward={mean_reward:.3f} "
                  f"SR={success_rate:.3f} SPL={mean_spl:.3f}")
    model = JevLiteModel(w_opt=best_w, w_done=model.w_done.copy())
    return model, logs
