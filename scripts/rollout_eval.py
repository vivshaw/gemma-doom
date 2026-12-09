import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.eval import imitation_rollout
from gemma_doom.model import GemmaDoomPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--wad", default="doom2.wad")
    parser.add_argument("--map", default="map01")
    parser.add_argument("--skill", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", default="13,14,15")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--load-window", type=int, default=16)
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()

    policy = GemmaDoomPolicy(device=args.device)
    policy.load(args.ckpt)
    print(f"loaded checkpoint {args.ckpt} (sample={args.sample})")

    wad = os.path.abspath(args.wad)
    results = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        r = imitation_rollout(
            lambda w: policy.predict(w, sample=args.sample), wad, doom_map=args.map, doom_skill=args.skill,
            max_steps=args.steps, window=args.load_window, seed=seed,
        )
        results.append(r)
        print(f"seed {seed}: steps={r['steps']} kills={r['kills']} hp={r['hp']} end={r['end_reason']}", flush=True)

    print(
        f"\nmean: steps={np.mean([r['steps'] for r in results]):.1f} "
        f"kills={np.mean([r['kills'] for r in results]):.2f} "
        f"ends={[r['end_reason'] for r in results]}"
    )
    print("gate: beat random baseline (4.33 kills, timeout survival)")


if __name__ == "__main__":
    main()
