"""加载官方 RxR-VLN-CE v0 的 guide json，运行时按语言筛选。"""

from __future__ import annotations

import gzip
import json
import os
from typing import Any

from habitat.core.dataset import Dataset
from habitat.core.registry import registry
from habitat.datasets.utils import VocabDict
from habitat.tasks.nav.nav import NavigationGoal
from habitat.tasks.vln.vln import InstructionData, VLNEpisode

_SCENE_PREFIX = "data/scene_datasets/"
_LANGS = {
    "en": frozenset({"en-US", "en-IN", "en"}),
    "hi": frozenset({"hi-IN", "hi"}),
    "te": frozenset({"te-IN", "te"}),
    "all": None,
}


def language_tags(name: str) -> frozenset[str] | None:
    key = (name or "en").strip().lower()
    if key not in _LANGS:
        raise ValueError(f"未知 RxR 语言 {name}，可选 en/hi/te/all")
    return _LANGS[key]


def instruction_language(episode: dict[str, Any]) -> str:
    instruction = episode.get("instruction")
    if isinstance(instruction, dict):
        return str(instruction.get("language") or "").strip()
    info = episode.get("info")
    if isinstance(info, dict):
        return str(info.get("language") or "").strip()
    return ""


def habitat_episode(raw: dict[str, Any], scenes_dir: str | None) -> VLNEpisode:
    instruction = raw.get("instruction") or {}
    if not isinstance(instruction, dict):
        instruction = {"instruction_text": str(instruction)}
    text = str(instruction.get("instruction_text") or "").strip()
    tokens = instruction.get("instruction_tokens")
    if not isinstance(tokens, list) or not tokens:
        tokens = [token for token in text.split() if token]
    info = dict(raw.get("info") or {})
    language = str(instruction.get("language") or info.get("language") or "").strip()
    if language:
        info["language"] = language
    if instruction.get("instruction_id") is not None:
        info["instruction_id"] = instruction["instruction_id"]
    scene_id = str(raw["scene_id"])
    if scenes_dir:
        if scene_id.startswith(_SCENE_PREFIX):
            scene_id = scene_id[len(_SCENE_PREFIX) :]
        scene_id = os.path.join(scenes_dir, scene_id)
    episode = VLNEpisode(
        episode_id=str(int(raw["episode_id"])),
        scene_id=scene_id,
        start_position=list(raw["start_position"]),
        start_rotation=list(raw["start_rotation"]),
        goals=list(raw["goals"]),
        reference_path=list(raw["reference_path"]),
        instruction=InstructionData(instruction_text=text, instruction_tokens=tokens),
        trajectory_id=int(raw["trajectory_id"]),
        info=info,
    )
    for index, goal in enumerate(episode.goals):
        if isinstance(goal, dict):
            episode.goals[index] = NavigationGoal(**goal)
    return episode


@registry.register_dataset(name="RxR-VLN-CE-v1")
class RxRVLNCEDataset(Dataset):
    """官方 `{split}_guide.json.gz`。语言由 RXR_LANG 决定。"""

    episodes: list[VLNEpisode]
    instruction_vocab: VocabDict

    def __init__(self, config: Any = None) -> None:
        self.episodes = []
        if config is None:
            return
        data_path = getattr(config, "data_path", None) or getattr(config, "DATA_PATH")
        split = getattr(config, "split", None) or getattr(config, "SPLIT")
        scenes_dir = getattr(config, "scenes_dir", None) or getattr(config, "SCENES_DIR")
        path = str(data_path).format(split=split, role="guide")
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        tags = language_tags(os.environ.get("RXR_LANG", "en"))
        words: list[str] = ["<unk>"]
        seen = {"<unk>"}
        for raw in payload["episodes"]:
            if tags is not None and instruction_language(raw) not in tags:
                continue
            episode = habitat_episode(raw, scenes_dir)
            for token in episode.instruction.instruction_tokens or []:
                text = str(token)
                if text not in seen:
                    seen.add(text)
                    words.append(text)
            self.episodes.append(episode)
        self.instruction_vocab = VocabDict(word_list=words)
        self.episodes = list(filter(self.build_content_scenes_filter(config), self.episodes))
