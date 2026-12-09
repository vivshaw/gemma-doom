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
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--gradient-checkpointing", action="store_true")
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

    policy = GemmaDoomPolicy(
        device=args.device,
        lora_rank=args.lora_rank,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )
    train_ds = SFTDataset(args.train)
    val_ds = SFTDataset(args.val)
    print(f"train windows: {len(train_ds)}, val windows: {len(val_ds)}, batch: {args.batch}")

    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=args.lr)
    order = rng.permutation(len(train_ds))[: args.steps]
    policy.train()
    t0 = time.time()
    running = []
    done = 0
    i = 0
    while done < args.steps:
        batch_idx = order[i : i + args.batch]
        i += len(batch_idx)
        windows = [train_ds[int(j)] for j in batch_idx]
        loss = policy.train_batch(windows) / args.accum
        loss.backward()
        running.append(float(loss.detach().item()) * args.accum)
        done += len(windows)
        if done % (args.accum * args.batch) < args.batch:
            torch.nn.utils.clip_grad_norm_(policy.trainable_parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if done % max(5, args.batch) < args.batch:
            speed = done / (time.time() - t0)
            print(f"step {done:5d}/{args.steps} loss {np.mean(running[-10:]):.4f} ({speed:.2f} steps/s)", flush=True)
        if done % args.eval_every < args.batch or done >= args.steps:
            indices = list(range(0, len(val_ds), max(1, len(val_ds) // args.eval_n)))[: args.eval_n]
            subset = [val_ds[j] for j in indices]
            metrics = evaluate_action_metrics(policy.predict, subset)
            print(
                f"  [eval @ {done}] exact_match={metrics['exact_match']:.3f} "
                f"weapon_acc={metrics['weapon_acc']:.3f} "
                f"mean_recall={np.mean(list(metrics['per_control_recall'].values())):.3f}",
                flush=True,
            )
            policy.train()
        if args.save_every and (done % args.save_every < args.batch or done >= args.steps):
            policy.save(args.out)
            print(f"  [checkpoint @ {done}] saved {args.out}", flush=True)

    majority = evaluate_action_metrics(majority_predict, [val_ds[j] for j in indices])
    print(f"majority on same subset: exact_match={majority['exact_match']:.3f}")
    policy.save(args.out)
    print(f"saved {args.out}")
    print("done")


if __name__ == "__main__":
    main()
