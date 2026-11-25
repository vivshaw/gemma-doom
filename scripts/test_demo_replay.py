import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.actions import ACTION_NAMES
from gemma_doom.demos import Demo, DemoHeader, TicCommand, parse_demo, quantize_actions, write_demo
from gemma_doom.env import DoomEnv

DEMO_PATH = Path("renders/synth_demo.lmp")


def build_demo():
    tics = []
    for _ in range(140):
        tics.append([TicCommand(forward=25, side=0, turn=0, buttons=0x01)])
    for _ in range(70):
        tics.append([TicCommand(forward=0, side=0, turn=1280, buttons=0)])
    for _ in range(70):
        tics.append([TicCommand(forward=0, side=0, turn=0, buttons=0)])
    return Demo(
        header=DemoHeader(version=109, skill=3, episode=1, map=1, players_in_game=(1, 0, 0, 0)),
        tics=tics,
    )


def main():
    demo = build_demo()
    DEMO_PATH.parent.mkdir(exist_ok=True)
    DEMO_PATH.write_bytes(write_demo(demo))
    from_disk = parse_demo(DEMO_PATH.read_bytes())
    assert from_disk.tic_count == 280
    actions, names, loss = quantize_actions(from_disk, skip=4)
    print(f"parsed {DEMO_PATH}: 280 tics -> {len(actions)} decision steps (loss={loss})")
    print(f"script: {[names[a] for a in actions[:3]]} ... {[names[a] for a in actions[35:38]]} ...")

    env = DoomEnv(scenario="basic", skip=4, audio=True, seed=13)
    obs = env.reset()
    start_frame = obs.frame.astype(int)
    start_ammo = obs.game_vars["ammo"]
    audio_energy = 0.0

    step = 0
    for action in actions:
        obs, reward, done, info = env.step(action)
        step += 1
        if obs is None:
            break
        if step == 35:
            after_fwd = obs.frame.astype(int)
            after_ammo = obs.game_vars["ammo"]
        if obs.audio is not None:
            audio_energy += float(np.abs(obs.audio).sum())
        if step == 52:
            after_turn = obs.frame.astype(int)

    moved = float(np.abs(after_fwd - start_frame).mean())
    fired = start_ammo != after_ammo
    turned = float(np.abs(after_turn - after_fwd).mean())
    print(f"moved (fwd 140 tics): mean frame diff {moved:.1f}")
    print(f"fired (atk 140 tics): ammo {start_ammo} -> {after_ammo}")
    print(f"turned (tl 70 tics): mean frame diff {turned:.1f}")
    print(f"audio energy during replay: {audio_energy:.0f}")
    env.close()

    checks = {
        "player moved": moved > 1.0,
        "gun fired": fired,
        "view turned": turned > 1.0,
        "audio captured": audio_energy > 0,
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not all(checks.values()):
        sys.exit(1)
    print("\ndemo self-replay through DoomEnv: PASS")


if __name__ == "__main__":
    main()
