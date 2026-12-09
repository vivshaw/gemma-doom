import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.eval import evaluate_action_metrics, majority_predict
from gemma_doom.loader import SFTDataset
from gemma_doom.model import GemmaDoomPolicy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="sft/train.jsonl")
    parser.add_argument("--val", default="sft/val.jsonl")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accum", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--eval-n", type=int, default=48)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--out", default="checkpoints/gemma_sft_smoke")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    policy = GemmaDoomPolicy(device=args.device, lora_rank=args.lora_rank)
    train_ds = SFTDataset(args.train)
    val_ds = SFTDataset(args.val)
    print(f"train windows: {len(train_ds)}, val windows: {len(val_ds)}")

    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=args.lr)
    order = rng.permutation(len(train_ds))[: args.steps]
    policy.train()
    t0 = time.time()
    running = []
    for i, idx in enumerate(order):
        window = train_ds[int(idx)]
        loss = policy.train_step(window) / args.accum
        loss.backward()
        running.append(float(loss.item()) * args.accum)
        if (i + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if (i + 1) % 5 == 0:
            speed = (i + 1) / (time.time() - t0)
            print(f"step {i+1:4d}/{args.steps} loss {np.mean(running[-10:]):.4f} ({speed:.2f} steps/s)", flush=True)
        if (i + 1) % args.eval_every == 0 or i == len(order) - 1:
            indices = list(range(0, len(val_ds), max(1, len(val_ds) // args.eval_n)))[: args.eval_n]
            subset = [val_ds[j] for j in indices]
            metrics = evaluate_action_metrics(policy.predict, subset)
            print(
                f"  [eval @ {i+1}] exact_match={metrics['exact_match']:.3f} "
                f"weapon_acc={metrics['weapon_acc']:.3f} "
                f"mean_recall={np.mean(list(metrics['per_control_recall'].values())):.3f}",
                flush=True,
            )
            policy.train()
        if args.save_every and (i + 1) % args.save_every == 0:
            policy.save(args.out)
            print(f"  [checkpoint @ {i+1}] saved {args.out}", flush=True)

    majority = evaluate_action_metrics(majority_predict, [val_ds[j] for j in indices])
    print(f"majority on same subset: exact_match={majority['exact_match']:.3f}")
    policy.save(args.out)
    print(f"saved {args.out}")
    print("done")


if __name__ == "__main__":
    main()
