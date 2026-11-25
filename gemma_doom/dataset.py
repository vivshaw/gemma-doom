import json
from pathlib import Path

import numpy as np
from vizdoom import Button, GameVariable, ScreenResolution

from gemma_doom.demos import CONTROLS, parse_demo_file, quantize_controls
from gemma_doom.env import CONTROL_BUTTONS, DoomEnv

CONTROL_ORDER = CONTROLS
BUTTON_INDEX = {b: i for i, b in enumerate(CONTROL_BUTTONS)}


def controls_to_command(controls, weapon, current_weapon):
    command = [0] * len(CONTROL_BUTTONS)
    if controls["forward"]:
        command[BUTTON_INDEX[Button.MOVE_FORWARD]] = 1
    if controls["back"]:
        command[BUTTON_INDEX[Button.MOVE_BACKWARD]] = 1
    if controls["strafe_l"]:
        command[BUTTON_INDEX[Button.MOVE_LEFT]] = 1
    if controls["strafe_r"]:
        command[BUTTON_INDEX[Button.MOVE_RIGHT]] = 1
    if controls["turn_l"]:
        command[BUTTON_INDEX[Button.TURN_LEFT]] = 1
    if controls["turn_r"]:
        command[BUTTON_INDEX[Button.TURN_RIGHT]] = 1
    if controls["attack"]:
        command[BUTTON_INDEX[Button.ATTACK]] = 1
    if controls["use"]:
        command[BUTTON_INDEX[Button.USE]] = 1
    if weapon and weapon != current_weapon:
        command[BUTTON_INDEX[getattr(Button, f"SELECT_WEAPON{weapon}")]] = 1
    return command


def replay_demo_to_shard(demo_path, out_path, doom_game_path, skip=4, resolution=ScreenResolution.RES_320X240):
    demo = parse_demo_file(demo_path)
    steps, conflicts = quantize_controls(demo, skip=skip)

    env = DoomEnv(
        scenario=None,
        skip=skip,
        resolution=resolution,
        audio=True,
        doom_game_path=doom_game_path,
        doom_map=f"map{demo.header.map:02d}",
        doom_skill=demo.header.skill + 1,
        episode_timeout=demo.tic_count + 7 * 35,
    )
    obs = env.reset()
    current_weapon = int(obs.game_vars["wpn"])

    frames, audios, statuses, controls, weapons, tics = [], [], [], [], [], []
    end_reason = "completed"
    recorded = 0
    for ctl in steps:
        command = controls_to_command(ctl, ctl["weapon"], current_weapon)
        frames.append(obs.frame)
        audios.append(obs.audio)
        statuses.append(obs.status)
        tics.append(obs.tic)
        controls.append([ctl[c] for c in CONTROL_ORDER])
        weapons.append(ctl["weapon"])
        recorded += 1
        obs, reward, done, info = env.step_command(command)
        if done:
            try:
                hp = int(env.game.get_game_variable(GameVariable.HEALTH))
            except Exception:
                hp = 1
            timeout_hit = env.game.is_episode_timeout_reached()
            if hp <= 0:
                end_reason = "death"
            elif timeout_hit:
                end_reason = "timeout"
            else:
                end_reason = "level_exit"
            break
        current_weapon = int(obs.game_vars["wpn"])

    try:
        kills = int(env.game.get_game_variable(GameVariable.KILLCOUNT))
    except Exception:
        kills = -1
    env.close()

    meta = {
        "demo": str(demo_path),
        "map": demo.header.map,
        "skill": demo.header.skill,
        "version": demo.header.version,
        "demo_tics": demo.tic_count,
        "steps_total": len(steps),
        "steps_recorded": recorded,
        "end_reason": end_reason,
        "kills": kills,
        "conflicts": conflicts,
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        frames=np.stack(frames).astype(np.uint8),
        audio=np.stack(audios).astype(np.int16),
        controls=np.array(controls, dtype=bool),
        weapon=np.array(weapons, dtype=np.int8),
        status=np.array(statuses),
        tic=np.array(tics, dtype=np.int32),
        meta=json.dumps(meta),
    )
    return meta


def build_all(demos_dir, out_dir, doom_game_path, skip=4):
    demo_files = sorted(Path(demos_dir).glob("**/*.lmp")) + sorted(Path(demos_dir).glob("**/*.LMP"))
    metas = []
    for demo_path in demo_files:
        shard = Path(out_dir) / (str(demo_path.relative_to(demos_dir)).replace("/", "__").rsplit(".", 1)[0] + ".npz")
        meta = replay_demo_to_shard(demo_path, shard, doom_game_path, skip=skip)
        metas.append(meta)
        size_mb = shard.stat().st_size / 1e6
        print(
            f"{meta['demo'].split('/')[-1]:12s} map{meta['map']:02d} {meta['steps_recorded']:4d}/{meta['steps_total']:<4d} steps "
            f"({100*meta['steps_recorded']/max(meta['steps_total'],1):3.0f}%) end={meta['end_reason']:10s} "
            f"kills={meta['kills']:3d} shard={size_mb:5.1f}MB"
        )
    manifest = Path(out_dir) / "manifest.json"
    manifest.write_text(json.dumps(metas, indent=2))
    total = sum(m["steps_recorded"] for m in metas)
    print(f"\n{len(metas)} shards, {total} recorded decision steps -> {out_dir}")
    return metas
