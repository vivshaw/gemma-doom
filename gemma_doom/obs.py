from dataclasses import dataclass, field

import numpy as np
from vizdoom import GameVariable

STATUS_VARS = [
    (GameVariable.HEALTH, "hp"),
    (GameVariable.ARMOR, "armor"),
    (GameVariable.SELECTED_WEAPON, "wpn"),
    (GameVariable.SELECTED_WEAPON_AMMO, "ammo"),
    (GameVariable.KILLCOUNT, "kills"),
    (GameVariable.ITEMCOUNT, "items"),
    (GameVariable.SECRETCOUNT, "secrets"),
    (GameVariable.DAMAGECOUNT, "dmg_out"),
    (GameVariable.DAMAGE_TAKEN, "dmg_in"),
]


@dataclass
class Observation:
    step: int
    tic: int
    frame: np.ndarray
    audio: np.ndarray | None
    status: str
    game_vars: dict = field(default_factory=dict)


def format_status(game_vars, tic, timeout):
    parts = [f"{name}={int(v)}" for v, (_, name) in zip(game_vars, STATUS_VARS)]
    parts.append(f"tic={tic}/{timeout}")
    return " ".join(parts)


def status_to_dict(game_vars):
    return {name: int(v) for v, (_, name) in zip(game_vars, STATUS_VARS)}


def audio_mono(audio: np.ndarray | None) -> np.ndarray | None:
    if audio is None or audio.size == 0:
        return None
    return audio.astype(np.float32).mean(axis=1) / 32768.0
