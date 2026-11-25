import json
from pathlib import Path

import numpy as np
from vizdoom import Button, DoomGame, GameVariable, Mode, ScreenFormat, ScreenResolution

from gemma_doom.demos import CONTROLS, parse_demo_file, quantize_controls
from gemma_doom.obs import STATUS_VARS, format_status, status_to_dict

CONTROL_ORDER = CONTROLS
ANALOG_TURN_SCALE = 1.5368
ANALOG_BUTTONS = [
    Button.TURN_LEFT_RIGHT_DELTA,
    Button.MOVE_FORWARD_BACKWARD_DELTA,
    Button.MOVE_LEFT_RIGHT_DELTA,
    Button.ATTACK,
    Button.USE,
    Button.SELECT_WEAPON1,
    Button.SELECT_WEAPON2,
    Button.SELECT_WEAPON3,
    Button.SELECT_WEAPON4,
    Button.SELECT_WEAPON5,
    Button.SELECT_WEAPON6,
    Button.SELECT_WEAPON7,
    Button.SELECT_WEAPON8,
]
BUTTON_INDEX = {b: i for i, b in enumerate(ANALOG_BUTTONS)}
VAR_INDEX = {v: i for i, (v, _) in enumerate(STATUS_VARS)}


def tic_to_analog_command(tic, current_weapon):
    command = [0] * len(ANALOG_BUTTONS)
    command[BUTTON_INDEX[Button.TURN_LEFT_RIGHT_DELTA]] = int(round(tic.turn * ANALOG_TURN_SCALE))
    command[BUTTON_INDEX[Button.MOVE_FORWARD_BACKWARD_DELTA]] = tic.forward
    command[BUTTON_INDEX[Button.MOVE_LEFT_RIGHT_DELTA]] = tic.side
    command[BUTTON_INDEX[Button.ATTACK]] = int(tic.attack)
    command[BUTTON_INDEX[Button.USE]] = int(tic.use)
    weapon = tic.weapon
    if weapon is not None and weapon + 1 != current_weapon:
        command[BUTTON_INDEX[getattr(Button, f"SELECT_WEAPON{weapon + 1}")]] = 1
    return command


def controls_to_command(controls, weapon, current_weapon):
    command = [0] * len(ANALOG_BUTTONS)
    if controls["forward"]:
        command[BUTTON_INDEX[Button.MOVE_FORWARD_BACKWARD_DELTA]] = 50
    if controls["back"]:
        command[BUTTON_INDEX[Button.MOVE_FORWARD_BACKWARD_DELTA]] = -50
    if controls["strafe_l"]:
        command[BUTTON_INDEX[Button.MOVE_LEFT_RIGHT_DELTA]] = -40
    if controls["strafe_r"]:
        command[BUTTON_INDEX[Button.MOVE_LEFT_RIGHT_DELTA]] = 40
    if controls["turn_l"]:
        command[BUTTON_INDEX[Button.TURN_LEFT_RIGHT_DELTA]] = int(1280 * ANALOG_TURN_SCALE)
    if controls["turn_r"]:
        command[BUTTON_INDEX[Button.TURN_LEFT_RIGHT_DELTA]] = -int(1280 * ANALOG_TURN_SCALE)
    if controls["attack"]:
        command[BUTTON_INDEX[Button.ATTACK]] = 1
    if controls["use"]:
        command[BUTTON_INDEX[Button.USE]] = 1
    if weapon and weapon != current_weapon:
        command[BUTTON_INDEX[getattr(Button, f"SELECT_WEAPON{weapon}")]] = 1
    return command


def _setup_analog_game(doom_game_path, doom_map, doom_skill, episode_timeout, resolution, seed):
    game = DoomGame()
    game.set_doom_game_path(doom_game_path)
    game.set_doom_map(doom_map)
    game.set_doom_skill(doom_skill)
    game.set_episode_timeout(episode_timeout)
    game.set_window_visible(False)
    game.set_mode(Mode.PLAYER)
    game.set_screen_format(ScreenFormat.RGB24)
    game.set_screen_resolution(resolution)
    game.clear_available_buttons()
    for b in ANALOG_BUTTONS:
        game.add_available_button(b)
    game.set_button_max_value(Button.TURN_LEFT_RIGHT_DELTA, int(32767 * ANALOG_TURN_SCALE) + 1)
    game.set_button_max_value(Button.MOVE_FORWARD_BACKWARD_DELTA, 50)
    game.set_button_max_value(Button.MOVE_LEFT_RIGHT_DELTA, 40)
    game.clear_available_game_variables()
    for var, _ in STATUS_VARS:
        game.add_available_game_variable(var)
    game.set_audio_buffer_enabled(True)
    if seed is not None:
        game.set_seed(seed)
    game.init()
    return game


def replay_demo_to_shard(
    demo_path,
    out_path,
    doom_game_path,
    skip=4,
    resolution=ScreenResolution.RES_320X240,
    seed=13,
    analog=True,
):
    demo = parse_demo_file(demo_path)
    steps, conflicts = quantize_controls(demo, skip=skip)
    tics = demo.player_tics(0)
    game = _setup_analog_game(
        doom_game_path,
        f"map{demo.header.map:02d}",
        demo.header.skill + 1,
        demo.tic_count + 7 * 35,
        resolution,
        seed,
    )
    spt = game.get_audio_sampling_rate() // 35
    zero_audio = np.zeros((skip * spt, 2), dtype=np.int16)

    frames, audios, statuses, controls, weapons, tics_rec = [], [], [], [], [], []
    end_reason = "completed"
    recorded = 0
    pending_audio = zero_audio
    current_weapon = 2

    n_steps = min(len(steps), (len(tics) + skip - 1) // skip)
    for step_idx in range(n_steps):
        state = game.get_state()
        if state is None:
            break
        frame = np.asarray(state.screen_buffer, dtype=np.uint8)
        status = format_status(state.game_variables, state.tic, game.get_episode_timeout())
        game_vars = status_to_dict(state.game_variables)
        current_weapon = int(game_vars["wpn"])
        chunk = tics[step_idx * skip : (step_idx + 1) * skip]

        frames.append(frame)
        audios.append(pending_audio)
        statuses.append(status)
        tics_rec.append(state.tic)
        controls.append([steps[step_idx][c] for c in CONTROL_ORDER])
        weapons.append(steps[step_idx]["weapon"])
        recorded += 1

        chunks = []
        ended = False
        for tic in chunk:
            if analog:
                command = tic_to_analog_command(tic, current_weapon)
            else:
                command = controls_to_command(steps[step_idx], steps[step_idx]["weapon"], current_weapon)
            game.set_action(command)
            game.advance_action(1, True)
            if game.is_episode_finished():
                ended = True
                break
            st = game.get_state()
            if st is not None:
                chunks.append(np.asarray(st.audio_buffer, dtype=np.int16))
        pending_audio = np.concatenate(chunks) if chunks else zero_audio
        if ended:
            try:
                hp = int(game.get_game_variable(GameVariable.HEALTH))
            except Exception:
                hp = 1
            if hp <= 0:
                end_reason = "death"
            elif game.is_episode_timeout_reached():
                end_reason = "timeout"
            else:
                end_reason = "level_exit"
            break

    try:
        kills = int(game.get_game_variable(GameVariable.KILLCOUNT))
    except Exception:
        kills = -1
    game.close()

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
        "analog": analog,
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
        tic=np.array(tics_rec, dtype=np.int32),
        meta=json.dumps(meta),
    )
    return meta


def build_all(demos_dir, out_dir, doom_game_path, skip=4, analog=True):
    demo_files = sorted(Path(demos_dir).glob("**/*.lmp")) + sorted(Path(demos_dir).glob("**/*.LMP"))
    demo_files = [f for f in demo_files if f.suffix.lower() == ".lmp"]
    metas = []
    for demo_path in demo_files:
        shard = Path(out_dir) / (str(demo_path.relative_to(demos_dir)).replace("/", "__").rsplit(".", 1)[0] + ".npz")
        meta = replay_demo_to_shard(demo_path, shard, doom_game_path, skip=skip, analog=analog)
        metas.append(meta)
        size_mb = shard.stat().st_size / 1e6
        print(
            f"{meta['demo'].split('/')[-1]:32s} map{meta['map']:02d} {meta['steps_recorded']:5d}/{meta['steps_total']:<5d} steps "
            f"({100*meta['steps_recorded']/max(meta['steps_total'],1):3.0f}%) end={meta['end_reason']:10s} "
            f"kills={meta['kills']:3d} shard={size_mb:6.1f}MB"
        )
    manifest = Path(out_dir) / "manifest.json"
    manifest.write_text(json.dumps(metas, indent=2))
    total = sum(m["steps_recorded"] for m in metas)
    print(f"\n{len(metas)} shards, {total} recorded decision steps -> {out_dir}")
    return metas
