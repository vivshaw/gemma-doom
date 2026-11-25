import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from gemma_doom.demos import CONTROLS

CONTROL_ALIASES = {
    "forward": "fwd",
    "back": "back",
    "strafe_l": "sl",
    "strafe_r": "sr",
    "turn_l": "tl",
    "turn_r": "tr",
    "attack": "atk",
    "use": "use",
}
CONTROL_ORDER = CONTROLS

OBS_TOKEN_ESTIMATE = {"frame": 256, "audio": 100, "status": 35, "action_text": 8}


def action_text(controls, weapon=0):
    parts = [CONTROL_ALIASES[name] for name, on in zip(CONTROL_ORDER, controls) if on]
    text = "+".join(parts) if parts else "idle"
    if weapon:
        text += f" w{int(weapon)}"
    return text


def is_val_split(shard_name):
    return int(hashlib.sha1(str(shard_name).encode()).hexdigest(), 16) % 5 == 0


def format_shards(data_dir, out_dir, window=16, stride=1, min_steps=16):
    shards = sorted(Path(data_dir).glob("*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shards in {data_dir}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    counts = {"episodes": 0, "skipped_short": 0, "train_windows": 0, "val_windows": 0}
    action_hist = Counter()
    train_path = out / "train.jsonl"
    val_path = out / "val.jsonl"

    with open(train_path, "w") as train_f, open(val_path, "w") as val_f:
        for shard in shards:
            z = np.load(shard, allow_pickle=False)
            controls = z["controls"]
            weapons = z["weapon"]
            n = controls.shape[0]
            if n < min_steps:
                counts["skipped_short"] += 1
                continue
            counts["episodes"] += 1
            val = is_val_split(shard.name)
            f = val_f if val else train_f
            for t in range(window - 1, n, stride):
                context = list(range(t - window + 1, t + 1))
                row = controls[t]
                weapon = int(weapons[t])
                rec = {
                    "shard": str(shard),
                    "ep_len": n,
                    "window": window,
                    "target": t,
                    "context": context,
                    "target_controls": [bool(x) for x in row],
                    "target_weapon": weapon,
                    "target_action_text": action_text(row, weapon),
                }
                f.write(json.dumps(rec) + "\n")
                action_hist[rec["target_action_text"]] += 1
                if val:
                    counts["val_windows"] += 1
                else:
                    counts["train_windows"] += 1

    per_step = sum(OBS_TOKEN_ESTIMATE.values())
    stats = {
        **counts,
        "window": window,
        "stride": stride,
        "est_tokens_per_window": per_step * window,
        "action_text_top20": action_hist.most_common(20),
        "action_text_unique": len(action_hist),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def validate(out_dir):
    errors = []
    splits = {}
    for split in ("train", "val"):
        path = Path(out_dir) / f"{split}.jsonl"
        shards = set()
        n = 0
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            n += 1
            shards.add(rec["shard"])
            if not (0 <= rec["target"] < rec["ep_len"]):
                errors.append(f"target out of range: {rec}")
            if rec["context"][-1] != rec["target"] or len(rec["context"]) != rec["window"]:
                errors.append(f"bad context: {rec['target']}")
            if action_text(rec["target_controls"], rec["target_weapon"]) != rec["target_action_text"]:
                errors.append(f"action text mismatch: {rec['target_action_text']}")
        splits[split] = (n, shards)
    overlap = splits["train"][1] & splits["val"][1]
    if overlap:
        errors.append(f"episode leakage between splits: {overlap}")
    return errors, splits
