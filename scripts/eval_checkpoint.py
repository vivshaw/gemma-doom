import argparse
import sys
from pathlib import Path

import imageio
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.baselines.ppo_cnn import CnnActorCritic, FrameStacker
from gemma_doom.env import DoomEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--scenario", default=None)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--out", default=None)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    scenario = args.scenario or ckpt.get("scenario", "basic")
    env = DoomEnv(scenario=scenario, skip=args.skip, audio=False)
    model = CnnActorCritic(ckpt["n_actions"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    stacker = FrameStacker()
    out = args.out or f"renders/eval_{scenario}.gif"
    frames = []
    returns = []
    for ep in range(args.episodes):
        obs = env.reset()
        stacker.reset(obs)
        ep_frames = [obs.frame]
        total = 0.0
        done = False
        while not done:
            with torch.no_grad():
                logits, _ = model(torch.as_tensor(stacker.frames[None]))
                if args.deterministic:
                    action = int(torch.argmax(logits[0]))
                else:
                    action = int(torch.multinomial(torch.softmax(logits[0], dim=-1), 1))
            obs, r, done, info = env.step(action)
            total += r
            if obs is not None:
                stacker.observe(obs)
                ep_frames.append(obs.frame)
        returns.append(total)
        frames.extend(ep_frames)
        print(f"episode {ep}: steps={len(ep_frames) - 1} return={total:.1f}")
    imageio.mimsave(out, frames, duration=args.skip / 35, loop=0)
    print(f"saved {out} ({len(frames)} frames, mean return {np.mean(returns):.1f})")
    env.close()


if __name__ == "__main__":
    main()
