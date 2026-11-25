import os

import numpy as np
import vizdoom
from vizdoom import Button, DoomGame, Mode, ScreenFormat, ScreenResolution

from gemma_doom.actions import ACTION_COMBOS, ACTION_COMBOS_DEATHMATCH
from gemma_doom.obs import Observation, STATUS_VARS, format_status, status_to_dict

TICS_PER_SECOND = 35

CONTROL_BUTTONS = [
    Button.MOVE_FORWARD,
    Button.MOVE_BACKWARD,
    Button.MOVE_LEFT,
    Button.MOVE_RIGHT,
    Button.TURN_LEFT,
    Button.TURN_RIGHT,
    Button.ATTACK,
    Button.USE,
    Button.SELECT_WEAPON1,
    Button.SELECT_WEAPON2,
    Button.SELECT_WEAPON3,
    Button.SELECT_WEAPON4,
    Button.SELECT_WEAPON5,
    Button.SELECT_WEAPON6,
    Button.SELECT_WEAPON7,
]


class DoomEnv:
    def __init__(
        self,
        scenario="basic",
        skip=4,
        resolution=ScreenResolution.RES_160X120,
        audio=True,
        seed=None,
        action_set="combat",
        doom_game_path=None,
        doom_map=None,
        doom_skill=None,
        episode_timeout=None,
    ):
        self.skip = skip
        self.audio_enabled = audio
        self.combos = ACTION_COMBOS if action_set == "combat" else ACTION_COMBOS_DEATHMATCH

        self.game = DoomGame()
        if scenario is None:
            if doom_game_path is None:
                raise ValueError("scenario=None requires doom_game_path")
            self.game.set_doom_game_path(doom_game_path)
            if doom_map is not None:
                self.game.set_doom_map(doom_map)
            if doom_skill is not None:
                self.game.set_doom_skill(doom_skill)
            if episode_timeout is not None:
                self.game.set_episode_timeout(episode_timeout)
            self.buttons = list(CONTROL_BUTTONS)
        else:
            self.buttons = sorted({b for combo in self.combos for b in combo}, key=lambda b: b.value)
            cfg = os.path.join(vizdoom.scenarios_path, f"{scenario}.cfg")
            self.game.load_config(cfg)
            if doom_game_path is not None:
                self.game.set_doom_game_path(doom_game_path)

        self.game.set_window_visible(False)
        self.game.set_mode(Mode.PLAYER)
        self.game.set_screen_format(ScreenFormat.RGB24)
        self.game.set_screen_resolution(resolution)
        self.game.clear_available_buttons()
        for b in self.buttons:
            self.game.add_available_button(b)
        self.game.clear_available_game_variables()
        for var, _ in STATUS_VARS:
            self.game.add_available_game_variable(var)
        if self.audio_enabled:
            self.game.set_audio_buffer_enabled(True)
        if seed is not None:
            self.game.set_seed(seed)
        self.game.init()

        self._samples_per_tic = self.game.get_audio_sampling_rate() // TICS_PER_SECOND
        self._pending_audio = None
        self._step = 0

    @property
    def n_actions(self):
        return len(self.combos)

    @property
    def audio_window_shape(self):
        if not self.audio_enabled:
            return None
        return (self.skip * self._samples_per_tic, 2)

    def reset(self):
        self.game.new_episode()
        self._step = 0
        self._pending_audio = self._zero_audio()
        return self._build_obs()

    def step(self, action_index):
        combo = self.combos[action_index]
        command = [1 if b in combo else 0 for b in self.buttons]
        return self.step_command(command)

    def step_command(self, command):
        reward = 0.0
        if self.audio_enabled:
            self.game.set_action(command)
            chunks = []
            for _ in range(self.skip):
                self.game.advance_action(1, True)
                reward += self.game.get_last_reward()
                if self.game.is_episode_finished():
                    break
                state = self.game.get_state()
                if state is not None:
                    chunks.append(np.asarray(state.audio_buffer, dtype=np.int16))
            if chunks:
                self._pending_audio = np.concatenate(chunks)
        else:
            reward = self.game.make_action(command, self.skip)

        self._step += 1
        done = self.game.is_episode_finished()
        obs = None if done else self._build_obs()
        info = {"episode_reward": self.game.get_total_reward()} if done else {}
        return obs, reward, done, info

    def save_state(self, path):
        self.game.save(path)

    def load_state(self, path):
        self.game.load(path)

    def close(self):
        self.game.close()

    def _zero_audio(self):
        if not self.audio_enabled:
            return None
        return np.zeros(self.audio_window_shape, dtype=np.int16)

    def _build_obs(self):
        state = self.game.get_state()
        if state is None:
            raise RuntimeError("episode finished but observation requested")
        audio = self._pending_audio
        self._pending_audio = self._zero_audio()
        return Observation(
            step=self._step,
            tic=state.tic,
            frame=np.asarray(state.screen_buffer, dtype=np.uint8),
            audio=audio,
            status=format_status(state.game_variables, state.tic, self.game.get_episode_timeout()),
            game_vars=status_to_dict(state.game_variables),
        )
