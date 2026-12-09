import json
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from gemma_doom.sft import action_text

TARGET_SAMPLE_RATE = 16000
SHARD_ARRAYS = ("frames", "audio", "controls", "weapon", "status")

ABLATIONS = ("full", "no_text", "no_audio", "video_only")


def resample_mono(audio, orig_sr=44100, target_sr=TARGET_SAMPLE_RATE):
    if audio is None or audio.size == 0:
        return None
    mono = audio.astype(np.float32).mean(axis=1) / 32768.0
    if orig_sr == target_sr:
        return mono
    n_out = int(round(len(mono) * target_sr / orig_sr))
    grid = np.arange(n_out, dtype=np.float32) * (orig_sr / target_sr)
    return np.interp(grid, np.arange(len(mono), dtype=np.float32), mono).astype(np.float32)


@dataclass
class Window:
    frames: np.ndarray
    audio: np.ndarray | None
    statuses: list
    past_actions: list
    target_controls: np.ndarray
    target_weapon: int
    target_action_text: str
    shard: str
    target: int
    ablation: str = "full"


class ShardCache:
    def __init__(self, byte_budget=1_500_000_000):
        self.byte_budget = byte_budget
        self.entries = OrderedDict()
        self.bytes = 0

    def _open_npy(self, shard):
        d = Path(str(shard) + ".d")
        if not d.is_dir():
            return None
        arrays = {}
        for key in SHARD_ARRAYS:
            path = d / f"{key}.npy"
            if not path.exists():
                return None
            if key in ("frames", "audio"):
                arrays[key] = np.load(path, mmap_mode="r")
            else:
                arrays[key] = np.load(path)
        return arrays

    def get(self, shard):
        shard = str(shard)
        if shard in self.entries:
            self.entries.move_to_end(shard)
            return self.entries[shard]
        mmap_arrays = self._open_npy(shard)
        if mmap_arrays is not None:
            return mmap_arrays
        z = np.load(shard, allow_pickle=False)
        arrays = {k: z[k] for k in SHARD_ARRAYS}
        size = arrays["frames"].nbytes + arrays["audio"].nbytes
        self.entries[shard] = arrays
        self.bytes += size
        while self.bytes > self.byte_budget and len(self.entries) > 1:
            _, evicted = self.entries.popitem(last=False)
            self.bytes -= evicted["frames"].nbytes + evicted["audio"].nbytes
        return arrays

    def stats(self):
        return {"episodes_cached": len(self.entries), "bytes": self.bytes}


class SFTDataset:
    def __init__(self, jsonl_path, ablation="full", shard_cache=None, audio_history=9):
        if ablation not in ABLATIONS:
            raise ValueError(f"ablation must be one of {ABLATIONS}")
        self.ablation = ablation
        self.audio_history = audio_history
        self.records = [json.loads(line) for line in Path(jsonl_path).read_text().splitlines()]
        self.cache = shard_cache or ShardCache()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        arrays = self.cache.get(rec["shard"])
        context = rec["context"]
        t = rec["target"]
        frames = arrays["frames"][context]
        statuses = [str(s) for s in arrays["status"][context]]
        controls = arrays["controls"]
        weapons = arrays["weapon"]
        past_actions = [action_text(controls[s], weapons[s]) for s in context[:-1]]
        audio = None
        if self.ablation not in ("no_audio", "video_only"):
            h = self.audio_history
            audio = []
            for s in context:
                lo = max(0, s - h + 1)
                chunk = arrays["audio"][lo : s + 1]
                merged = chunk if chunk.ndim == 2 else np.concatenate(chunk, axis=0)
                audio.append(resample_mono(merged))
        if self.ablation in ("no_text", "video_only"):
            statuses = [""] * len(statuses)
        return Window(
            frames=frames,
            audio=audio,
            statuses=statuses,
            past_actions=past_actions,
            target_controls=np.asarray(rec["target_controls"], dtype=bool),
            target_weapon=rec["target_weapon"],
            target_action_text=rec["target_action_text"],
            shard=rec["shard"],
            target=t,
            ablation=self.ablation,
        )
