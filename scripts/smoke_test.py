import argparse
import os
import random
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.actions import ACTION_COMBOS, ACTION_NAMES
from gemma_doom.env import DoomEnv, TICS_PER_SECOND
from gemma_doom.obs import audio_mono


def save_wav(path, audio, rate):
    with wave.open(path, "wb") as f:
        f.setnchannels(audio.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(audio.tobytes())


def run_policy(env, policy, n_steps, label):
    obs = env.reset()
    total = 0.0
    frames = [obs.frame]
    audio_chunks = []
    audio_energy = 0.0
    for _ in range(n_steps):
        action = policy()
        obs, r, done, info = env.step(action)
        total += r
        if obs is not None:
            frames.append(obs.frame)
            if obs.audio is not None:
                audio_chunks.append(obs.audio)
                audio_energy += float(np.abs(audio_mono(obs.audio)).sum())
        if done:
            obs = env.reset()
            frames.append(obs.frame)
    print(f"[{label}] steps={n_steps} total_reward={total:.1f} audio_energy={audio_energy:.2f}")
    return frames, audio_chunks, total, audio_energy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="basic")
    parser.add_argument("--n-steps", type=int, default=80)
    parser.add_argument("--skip", type=int, default=4)
    args = parser.parse_args()

    env = DoomEnv(scenario=args.scenario, skip=args.skip, audio=True, seed=13)
    rate = env.game.get_audio_sampling_rate()

    print(f"scenario={args.scenario} skip={args.skip} ({TICS_PER_SECOND / args.skip:.2f} decisions/sec)")
    print(f"actions ({env.n_actions}):")
    for i, (combo, name) in enumerate(zip(ACTION_COMBOS, ACTION_NAMES)):
        print(f"  {i:2d} {name:8s} {[b.name for b in combo]}")
    print(f"frame: {env.game.get_screen_width()}x{env.game.get_screen_height()} RGB24")
    print(f"audio: {env.audio_window_shape} int16 stereo @ {rate}Hz (window = 1 decision step)")

    obs = env.reset()
    print(f"sample status line: {obs.status}")

    rng = random.Random(13)
    random_frames, random_audio, random_total, random_energy = run_policy(
        env, lambda: rng.randrange(env.n_actions), args.n_steps, "random"
    )

    atk_idx = ACTION_NAMES.index("atk")
    script_frames, script_audio, script_total, script_energy = run_policy(
        env, lambda: atk_idx, args.n_steps, "scripted-atk"
    )

    os.makedirs("renders", exist_ok=True)
    from PIL import Image

    for i, frame in enumerate(script_frames[:8]):
        Image.fromarray(frame).save(f"renders/smoke_{args.scenario}_{i:03d}.png")
    if random_audio:
        save_wav(f"renders/smoke_{args.scenario}_random.wav", np.concatenate(random_audio), rate)
    if script_audio:
        save_wav(f"renders/smoke_{args.scenario}_atk.wav", np.concatenate(script_audio), rate)

    checks = {
        "frame shape": obs.frame.ndim == 3 and obs.frame.dtype == np.uint8,
        "audio window": env.audio_window_shape is not None and env.audio_window_shape[0] == args.skip * (rate // TICS_PER_SECOND),
        "status text": "hp=" in obs.status and "tic=" in obs.status,
        "audio active during attack": script_energy > 0,
        "policies differ": random_total != script_total,
    }
    print("\nchecks:")
    ok = True
    for name, passed in checks.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {name}")
        ok = ok and passed
    env.close()
    if not ok:
        sys.exit(1)
    print("\nsmoke test passed")


if __name__ == "__main__":
    main()
