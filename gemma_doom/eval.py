import numpy as np
from vizdoom import GameVariable, ScreenResolution

from gemma_doom.dataset import _setup_analog_game, controls_to_command
from gemma_doom.demos import CONTROLS
from gemma_doom.loader import Window, resample_mono
from gemma_doom.obs import STATUS_VARS, format_status, status_to_dict

CONTROL_ORDER = CONTROLS

CORPUS_CONTROL_RATES = {
    "forward": 0.57,
    "back": 0.05,
    "strafe_l": 0.16,
    "strafe_r": 0.16,
    "turn_l": 0.14,
    "turn_r": 0.13,
    "attack": 0.06,
    "use": 0.03,
}


def evaluate_action_metrics(predict_batch_fn, windows, batch_size=8):
    n = len(windows)
    exact = 0
    per_control_tp = np.zeros(len(CONTROL_ORDER), dtype=np.int64)
    per_control_pred = np.zeros(len(CONTROL_ORDER), dtype=np.int64)
    per_control_true = np.zeros(len(CONTROL_ORDER), dtype=np.int64)
    weapon_correct = 0
    targets = [(np.asarray(w.target_controls, dtype=bool), int(w.target_weapon)) for w in windows]
    for i in range(0, n, batch_size):
        chunk = windows[i : i + batch_size]
        preds = predict_batch_fn(chunk)
        for pred, (tgt_controls, tgt_weapon) in zip(preds, targets[i : i + batch_size]):
            pred_controls = np.asarray(pred[0], dtype=bool)
            if (pred_controls == tgt_controls).all() and int(pred[1]) == tgt_weapon:
                exact += 1
            per_control_tp += pred_controls & tgt_controls
            per_control_pred += pred_controls
            per_control_true += tgt_controls
            if int(pred[1]) == tgt_weapon:
                weapon_correct += 1
    precision = np.divide(per_control_tp, per_control_pred, out=np.zeros_like(per_control_tp, dtype=float), where=per_control_pred > 0)
    recall = np.divide(per_control_tp, per_control_true, out=np.zeros_like(per_control_tp, dtype=float), where=per_control_true > 0)
    return {
        "n": n,
        "exact_match": exact / n,
        "weapon_acc": weapon_correct / n,
        "per_control_precision": {c: round(float(p), 3) for c, p in zip(CONTROL_ORDER, precision)},
        "per_control_recall": {c: round(float(r), 3) for c, r in zip(CONTROL_ORDER, recall)},
    }


def majority_predict(windows):
    return [(np.zeros(len(CONTROL_ORDER), dtype=bool), 0) for _ in windows]


def imitation_rollout(policy_fn, doom_game_path, doom_map="map01", doom_skill=4, max_steps=300, window=16, seed=13):
    game = _setup_analog_game(
        doom_game_path,
        doom_map,
        doom_skill,
        max_steps * 4 + 7 * 35,
        ScreenResolution.RES_320X240,
        seed,
    )
    spt = game.get_audio_sampling_rate() // 35
    skip = 4
    frames, audios, statuses, past_actions = [], [], [], []
    pending_audio = np.zeros((skip * spt, 2), dtype=np.int16)
    steps = 0
    kills = 0
    hp = 100
    end_reason = "timeout"
    current_weapon = 2

    while steps < max_steps:
        state = game.get_state()
        if state is None:
            break
        frame = np.asarray(state.screen_buffer, dtype=np.uint8)
        status = format_status(state.game_variables, state.tic, game.get_episode_timeout())
        game_vars = status_to_dict(state.game_variables)
        current_weapon = int(game_vars["wpn"])
        frames.append(frame)
        audios.append(pending_audio)
        statuses.append(status)
        if len(frames) > window:
            frames.pop(0)
            audios.pop(0)
            statuses.pop(0)
            past_actions.pop(0)

        audio_history = 9
        trailing = []
        for k in range(len(audios)):
            lo = max(0, k - audio_history + 1)
            chunk = audios[lo : k + 1]
            merged = chunk[0] if len(chunk) == 1 else np.concatenate(chunk, axis=0)
            trailing.append(resample_mono(merged))

        w = Window(
            frames=np.stack(frames),
            audio=trailing if trailing else None,
            statuses=list(statuses),
            past_actions=list(past_actions),
            target_controls=np.zeros(len(CONTROL_ORDER), dtype=bool),
            target_weapon=0,
            target_action_text="",
            shard="rollout",
            target=steps,
        )
        controls, weapon = policy_fn(w)
        controls = np.asarray(controls, dtype=bool)
        controls = dict(zip(CONTROL_ORDER, controls.tolist()))
        command = controls_to_command(controls, weapon, current_weapon)
        past_actions_text = "+".join(c for c in CONTROL_ORDER if controls[c]) or "idle"
        past_actions.append(past_actions_text)

        chunks = []
        ended = False
        for _ in range(skip):
            game.set_action(command)
            game.advance_action(1, True)
            if game.is_episode_finished():
                ended = True
                break
            st = game.get_state()
            if st is not None:
                chunks.append(np.asarray(st.audio_buffer, dtype=np.int16))
        pending_audio = np.concatenate(chunks) if chunks else np.zeros((skip * spt, 2), dtype=np.int16)
        steps += 1
        if ended:
            try:
                hp = int(game.get_game_variable(GameVariable.HEALTH))
            except Exception:
                hp = 1
            end_reason = "death" if hp <= 0 else "level_exit"
            break

    try:
        kills = int(game.get_game_variable(GameVariable.KILLCOUNT))
        hp = int(game.get_game_variable(GameVariable.HEALTH))
    except Exception:
        pass
    game.close()
    return {"steps": steps, "kills": kills, "hp": hp, "end_reason": end_reason}


def idle_policy(window):
    return np.zeros(len(CONTROL_ORDER), dtype=bool), 0


def forward_policy(window):
    controls = np.zeros(len(CONTROL_ORDER), dtype=bool)
    controls[CONTROL_ORDER.index("forward")] = True
    return controls, 0


def random_policy(rng=None):
    rng = rng or np.random.default_rng()
    order = list(CONTROL_ORDER)

    def policy(window):
        controls = np.array([rng.random() < CORPUS_CONTROL_RATES[c] for c in order], dtype=bool)
        return controls, 0

    return policy
