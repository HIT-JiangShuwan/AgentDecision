"""从 R2R 和 RxR 的 val_unseen 构造强化学习 episode 池。"""

from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path
from typing import Any

from .branch import split_quota
from .holdout import HOLDOUT_SCENES

DATA_ROOT = Path('/data/yinxin/VLN-CE/data/datasets')
SPLIT = 'val_unseen'
DATASETS = {
    'r2r': DATA_ROOT / f'R2R_VLNCE_v1-3_preprocessed/{SPLIT}/{SPLIT}.json.gz',
    'rxr': DATA_ROOT / f'RxR_VLNCE_v0/{SPLIT}/{SPLIT}_guide.json.gz',
}
LANGUAGES = {
    'en': frozenset({'en-US', 'en-IN', 'en'}),
    'hi': frozenset({'hi-IN', 'hi'}),
    'te': frozenset({'te-IN', 'te'}),
    'all': None,
}


def load_reachable(path: Path) -> set[tuple[str, int]]:
    """exec_reached 为真的 (scene_id, episode_id)。"""

    keys: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("exec_reached"):
                keys.add((str(row["scene_id"]), int(row["episode_id"])))
    return keys


def apply_reachable(rows: list[dict[str, Any]], reachable: dict[str, set[tuple[str, int]]]) -> list[dict[str, Any]]:
    kept = []
    for row in rows:
        keys = reachable.get(str(row["dataset"]))
        if keys is None:
            kept.append(row)
            continue
        if (str(row["scene_id"]), int(row["episode_id"])) in keys:
            kept.append(row)
    return kept


def build_pool(paths: dict[str, Path], rxr_lang: str, split: str = SPLIT) -> list[dict[str, Any]]:
    tags = LANGUAGES[rxr_lang]
    rows = []
    seen = set()
    for dataset, path in paths.items():
        if dataset not in DATASETS:
            raise ValueError(f'不支持的数据集: {dataset}')
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            episodes = json.load(stream)['episodes']
        for episode in episodes:
            language = str((episode.get('instruction') or {}).get('language') or '')
            if dataset == 'rxr' and tags is not None and language not in tags:
                continue
            scene = Path(episode['scene_id']).parent.name
            if scene in HOLDOUT_SCENES:
                continue
            episode_id = int(episode['episode_id'])
            key = (dataset, scene, episode_id)
            if key in seen:
                raise ValueError(f'重复 episode: {key}')
            seen.add(key)
            row = {'dataset': dataset, 'split': split, 'scene_id': scene,
                   'episode_id': episode_id, 'pass_rate': 0.5}
            if dataset == 'rxr':
                row['language'] = language
            rows.append(row)
    return rows


def select_train_rows(rows: list[dict[str, Any]], limit: int, rng: random.Random,
                      rxr_lang: str) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError('limit 必须大于 0')
    tags = LANGUAGES[rxr_lang]
    buckets: dict[str, list[dict[str, Any]]] = {'r2r': [], 'rxr': []}
    seen = set()
    for row in rows:
        dataset = row.get('dataset')
        if dataset not in buckets or row.get('split') != SPLIT:
            raise ValueError(f'训练池只允许标注 dataset=r2r/rxr、split={SPLIT} 的 episode')
        key = (dataset, str(row['scene_id']), int(row['episode_id']))
        if key in seen:
            raise ValueError(f'重复 episode: {key}')
        seen.add(key)
        if dataset == 'rxr' and tags is not None and row.get('language') not in tags:
            raise ValueError(f'RxR 语言与 --rxr-lang={rxr_lang} 不一致: {key}')
        if 0.1 < float(row.get('pass_rate', 0.5)) < 0.9:
            buckets[dataset].append(row)
    active = [name for name, bucket in buckets.items() if bucket]
    if not active:
        return []
    quota = split_quota(limit, tuple((name, 1.0 / len(active)) for name in active))
    chosen = []
    spare = []
    for name in active:
        rng.shuffle(buckets[name])
        chosen.extend(buckets[name][:quota[name]])
        spare.extend(buckets[name][quota[name]:])
    rng.shuffle(spare)
    chosen.extend(spare[:max(0, limit - len(chosen))])
    rng.shuffle(chosen)
    return chosen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='构造 R2R/RxR val_unseen RL 池')
    parser.add_argument('--r2r', default=str(DATASETS['r2r']))
    parser.add_argument('--rxr', default=str(DATASETS['rxr']))
    parser.add_argument('--rxr-lang', choices=tuple(LANGUAGES), default='en')
    parser.add_argument('--r2r-reachable', default='')
    parser.add_argument('--rxr-reachable', default='')
    parser.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    rows = build_pool({'r2r': Path(args.r2r), 'rxr': Path(args.rxr)}, args.rxr_lang)
    reachable: dict[str, set[tuple[str, int]]] = {}
    if args.r2r_reachable:
        reachable['r2r'] = load_reachable(Path(args.r2r_reachable))
    if args.rxr_reachable:
        reachable['rxr'] = load_reachable(Path(args.rxr_reachable))
    if reachable:
        rows = apply_reachable(rows, reachable)
    if not rows:
        raise ValueError('训练池为空，请检查数据和 RxR 语言')
    dest = Path(args.output)
    if dest.exists():
        raise FileExistsError(f'不会覆盖已有训练池: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'训练池 split={SPLIT}: R2R={sum(row["dataset"] == "r2r" for row in rows)} '
          f'RxR={sum(row["dataset"] == "rxr" for row in rows)} -> {dest}')


if __name__ == '__main__':
    main()
