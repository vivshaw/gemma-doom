import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.eval import (
    evaluate_action_metrics,
    forward_policy,
    idle_policy,
    imitation_rollout,
    majority_predict,
    random_policy,
)
from gemma_doom.loader import SFTDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", default="sft")
    parser.add_argument("--wad", default="doom2.wad")
    parser.add_argument("--map", default="map01")
    parser.add_argument("--rollout-steps", type=int, default=300)
    parser.add_argument("--rollout-seeds", type=int, default=3)
    args = parser.parse_args()

    wad = os.path.abspath(args.wad)
    val = SFTDataset(Path(args.sft) / "val.jsonl")
    print(f"val dataset: {len(val)} windows")

    w = val[0]
    print(f"window materialization: frames {w.frames.shape} {w.frames.dtype}, "
          f"audio {None if w.audio is None else [len(a) for a in w.audio[:3]]}..., {len(w.statuses)} statuses, "
          f"{len(w.past_actions)} past actions, target '{w.target_action_text}'")
    assert w.frames.shape[0] == len(w.past_actions) + 1
    assert w.audio is None or (isinstance(w.audio, list) and len(w.audio) == w.frames.shape[0])

    for ablation in ("no_text", "no_audio", "video_only"):
        ds = SFTDataset(Path(args.sft) / "val.jsonl", ablation=ablation)
        wa = ds[0]
        assert (ablation in ("no_text", "video_only")) == (wa.statuses[0] == "")
        assert (ablation in ("no_audio", "video_only")) == (wa.audio is None)
    print("ablation flags OK (no_text / no_audio / video_only)")

    val_windows = [val[i] for i in range(len(val))]
    majority = evaluate_action_metrics(majority_predict, val_windows)
    print(f"\nmajority baseline (all-idle): exact_match={majority['exact_match']:.3f} "
          f"weapon_acc={majority['weapon_acc']:.3f}")
    print(f"  per-control recall: {majority['per_control_recall']}")

    print(f"\nimitation rollouts on {args.map} UV ({args.rollout_steps} step cap):")
    for name, policy in [
        ("idle", idle_policy),
        ("forward", forward_policy),
        ("random(corpus rates)", random_policy(np.random.default_rng(0))),
    ]:
        results = [imitation_rollout(policy, wad, doom_map=args.map, doom_skill=4, max_steps=args.rollout_steps, seed=13 + i) for i in range(args.rollout_seeds)]
        steps = np.mean([r["steps"] for r in results])
        kills = np.mean([r["kills"] for r in results])
        print(f"  {name:22s} steps={steps:6.1f} kills={kills:5.2f} "
              f"ends={[r['end_reason'] for r in results]}")

    print("\ngate numbers established: SFT must beat majority exact_match and rollouts must beat random")


if __name__ == "__main__":
    main()
