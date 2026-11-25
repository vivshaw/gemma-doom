import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.distributions import Categorical

from gemma_doom.actions import ACTION_NAMES
from gemma_doom.env import DoomEnv


class FrameStacker:
    def __init__(self, n_stack=4, size=84):
        self.n_stack = n_stack
        self.size = size
        self.frames = None

    def _gray(self, frame):
        gray = frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        img = Image.fromarray(gray.astype(np.uint8), mode="L")
        return np.asarray(img.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 255.0

    def reset(self, obs):
        g = self._gray(obs.frame)
        self.frames = np.stack([g] * self.n_stack)
        return self.frames

    def observe(self, obs):
        g = self._gray(obs.frame)
        if self.frames is None:
            self.frames = np.stack([g] * self.n_stack)
        else:
            self.frames = np.concatenate([self.frames[1:], g[None]])
        return self.frames


class CnnActorCritic(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(4, 32, 8, 4),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(7 * 7 * 64, 512), nn.ReLU())
        self.pi = nn.Linear(512, n_actions)
        self.v = nn.Linear(512, 1)
        nn.init.zeros_(self.v.weight)
        nn.init.zeros_(self.v.bias)

    def forward(self, x):
        h = self.head(self.backbone(x))
        return self.pi(h), self.v(h).squeeze(-1)


def collect_rollout(envs, stackers, model, device, rollout_steps, reward_scale=1.0):
    n = len(envs)
    obs = np.zeros((rollout_steps, n, 4, 84, 84), np.float32)
    actions = np.zeros((rollout_steps, n), np.int64)
    logps = np.zeros((rollout_steps, n), np.float32)
    rewards = np.zeros((rollout_steps, n), np.float32)
    dones = np.zeros((rollout_steps, n), np.float32)
    values = np.zeros((rollout_steps, n), np.float32)
    episode_returns = []

    model.eval()
    with torch.no_grad():
        for t in range(rollout_steps):
            x = torch.as_tensor(np.stack([s.frames for s in stackers]), device=device)
            logits, v = model(x)
            dist = Categorical(logits=logits)
            a = dist.sample()
            obs[t] = x.cpu().numpy()
            actions[t] = a.cpu().numpy()
            logps[t] = dist.log_prob(a).cpu().numpy()
            values[t] = v.cpu().numpy()
            for i, (env, stacker) in enumerate(zip(envs, stackers)):
                step_obs, r, done, info = env.step(int(a[i]))
                rewards[t, i] = r * reward_scale
                dones[t, i] = float(done)
                if done:
                    episode_returns.append(info["episode_reward"])
                    step_obs = env.reset()
                stacker.observe(step_obs)

        last_x = torch.as_tensor(np.stack([s.frames for s in stackers]), device=device)
        _, last_v = model(last_x)
        last_v = last_v.cpu().numpy()
    return obs, actions, logps, rewards, dones, values, last_v, episode_returns


def compute_gae(rewards, values, dones, last_v, gamma=0.99, lam=0.95):
    t_steps, n = rewards.shape
    adv = np.zeros_like(rewards)
    gae = np.zeros(n, np.float32)
    for t in reversed(range(t_steps)):
        next_v = last_v if t == t_steps - 1 else values[t + 1]
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_v * non_terminal - values[t]
        gae = delta + gamma * lam * non_terminal * gae
        adv[t] = gae
    return adv, adv + values


def update(model, optimizer, obs, actions, logps, adv, ret, epochs=4, minibatch=256, clip=0.2, ent_coef=0.01, vf_coef=0.5, device="cpu"):
    model.train()
    flat_obs = torch.as_tensor(obs.reshape(-1, 4, 84, 84), device=device)
    flat_act = torch.as_tensor(actions.reshape(-1), device=device)
    flat_logp = torch.as_tensor(logps.reshape(-1), device=device)
    flat_adv = torch.as_tensor(adv.reshape(-1), device=device)
    flat_ret = torch.as_tensor(ret.reshape(-1), device=device)
    flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

    n = flat_obs.shape[0]
    stats = []
    for _ in range(epochs):
        idx = torch.randperm(n, device=device)
        for start in range(0, n, minibatch):
            mb = idx[start : start + minibatch]
            logits, v = model(flat_obs[mb])
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(flat_act[mb])
            ratio = torch.exp(new_logp - flat_logp[mb])
            clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
            pi_loss = -torch.min(ratio * flat_adv[mb], clipped * flat_adv[mb]).mean()
            v_loss = nn.functional.smooth_l1_loss(v, flat_ret[mb])
            entropy = dist.entropy().mean()
            loss = pi_loss + vf_coef * v_loss - ent_coef * entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            with torch.no_grad():
                approx_kl = (flat_logp[mb] - new_logp).mean().item()
            stats.append((pi_loss.item(), v_loss.item(), entropy.item(), approx_kl))
    arr = np.array(stats)
    return arr.mean(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="basic")
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--skip", type=int, default=4)
    parser.add_argument("--reward-scale", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-dir", default="checkpoints")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--solve-threshold", type=float, default=50.0)
    args = parser.parse_args()

    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    envs = []
    stackers = []
    for i in range(args.n_envs):
        env = DoomEnv(scenario=args.scenario, skip=args.skip, audio=False, seed=args.seed + i)
        envs.append(env)
        stackers.append(FrameStacker())
        stackers[-1].reset(env.reset())

    model = CnnActorCritic(envs[0].n_actions).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    os.makedirs(args.save_dir, exist_ok=True)
    tag = f"ppo_cnn_{args.scenario}"

    total = 0
    rollout_idx = 0
    returns_hist = []
    t_start = time.time()
    solved = False
    while total < args.total_steps:
        obs, actions, logps, rewards, dones, values, last_v, ep_returns = collect_rollout(
            envs, stackers, model, device, args.rollout_steps, args.reward_scale
        )
        adv, ret = compute_gae(rewards, values, dones, last_v)
        pi_loss, v_loss, entropy, approx_kl = update(model, optimizer, obs, actions, logps, adv, ret, device=device)
        total += rewards.shape[0] * rewards.shape[1]
        rollout_idx += 1
        returns_hist.extend(ep_returns)

        if rollout_idx % 10 == 0:
            mean_ret = float(np.mean(returns_hist[-50:])) if returns_hist else float("nan")
            sps = total / (time.time() - t_start)
            print(
                f"steps={total} rollouts={rollout_idx} mean_return={mean_ret:8.2f} "
                f"pi={pi_loss:.4f} v={v_loss:.4f} H={entropy:.3f} kl={approx_kl:.4f} sps={sps:.0f}"
            )
            torch.save(
                {"model": model.state_dict(), "scenario": args.scenario, "n_actions": envs[0].n_actions},
                os.path.join(args.save_dir, f"{tag}.pt"),
            )
            if mean_ret >= args.solve_threshold and not solved:
                solved = True
                print(f"SOLVED: mean return {mean_ret:.2f} >= {args.solve_threshold}")

    torch.save(
        {"model": model.state_dict(), "scenario": args.scenario, "n_actions": envs[0].n_actions},
        os.path.join(args.save_dir, f"{tag}_final.pt"),
    )
    for env in envs:
        env.close()
    print("done")


if __name__ == "__main__":
    main()
