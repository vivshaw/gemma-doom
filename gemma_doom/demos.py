from dataclasses import dataclass

BT_ATTACK = 0x01
BT_USE = 0x02
BT_CHANGE = 0x04
BT_SPECIAL = 0x80
BT_WEAPONSHIFT = 3
DEMO_MARKER = 0x80
LONGTICS_VERSION = 111
TICS_PER_SECOND = 35

FORWARD_THRESHOLD = 12
SIDE_THRESHOLD = 12
TURN_THRESHOLD = 512

CONTROLS = ("forward", "back", "strafe_l", "strafe_r", "turn_l", "turn_r", "attack", "use")


@dataclass
class DemoHeader:
    version: int
    skill: int
    episode: int
    map: int
    deathmatch: int = 0
    respawn: int = 0
    fast: int = 0
    nomonsters: int = 0
    consoleplayer: int = 0
    players_in_game: tuple = (1, 0, 0, 0)

    @property
    def single_player(self):
        return sum(self.players_in_game) == 1


@dataclass
class TicCommand:
    forward: int
    side: int
    turn: int
    buttons: int

    @property
    def attack(self):
        return bool(self.buttons & BT_ATTACK)

    @property
    def use(self):
        return bool(self.buttons & BT_USE)

    @property
    def weapon(self):
        if self.buttons & BT_CHANGE:
            return (self.buttons >> BT_WEAPONSHIFT) & 0x7
        return None


@dataclass
class Demo:
    header: DemoHeader
    tics: list
    longtics: bool = False

    @property
    def tic_count(self):
        return len(self.tics)

    @property
    def duration_seconds(self):
        return self.tic_count / TICS_PER_SECOND

    def player_tics(self, player=0):
        order = [i for i, in_game in enumerate(self.header.players_in_game) if in_game]
        if player not in order:
            raise ValueError(f"player {player} not in game")
        idx = order.index(player)
        return [tic[idx] for tic in self.tics]


def _signed(b):
    return b - 256 if b >= 128 else b


def _signed16(v):
    return v - 65536 if v >= 32768 else v


def parse_demo(data):
    if len(data) < 8:
        raise ValueError("demo too short")
    version = data[0]
    old = 0 <= version <= 4
    longtics = version == LONGTICS_VERSION
    if not (old or 100 <= version <= 109 or longtics):
        raise ValueError(f"unsupported demo version {version} (vanilla formats only)")
    pos = 1
    skill, episode, map_ = data[pos], data[pos + 1], data[pos + 2]
    pos += 3
    if old:
        deathmatch = respawn = fast = nomonsters = consoleplayer = 0
    else:
        deathmatch, respawn, fast, nomonsters, consoleplayer = data[pos : pos + 5]
        pos += 5
    players_in_game = tuple(data[pos : pos + 4])
    pos += 4
    active = [i for i, in_game in enumerate(players_in_game) if in_game]
    if not active:
        raise ValueError("no players in game")

    tics = []
    n = len(data)
    tic_size = 5 if longtics else 4
    while pos + tic_size * len(active) <= n:
        if data[pos] == DEMO_MARKER:
            break
        cmds = []
        valid = True
        for _ in active:
            if data[pos] == DEMO_MARKER:
                valid = False
                break
            forward = _signed(data[pos])
            side = _signed(data[pos + 1])
            if longtics:
                turn = _signed16(data[pos + 2] | (data[pos + 3] << 8))
                buttons = data[pos + 4]
                pos += 5
            else:
                turn = _signed16(data[pos + 2] << 8)
                buttons = data[pos + 3]
                pos += 4
            cmds.append(TicCommand(forward, side, turn, buttons))
        if not valid:
            break
        tics.append(cmds)

    header = DemoHeader(
        version=version,
        skill=skill,
        episode=episode,
        map=map_,
        deathmatch=deathmatch,
        respawn=respawn,
        fast=fast,
        nomonsters=nomonsters,
        consoleplayer=consoleplayer,
        players_in_game=players_in_game,
    )
    return Demo(header=header, tics=tics, longtics=longtics)


def write_demo(demo):
    h = demo.header
    out = bytearray()
    out.append(h.version)
    out.append(h.skill)
    out.append(h.episode)
    out.append(h.map)
    if not (0 <= h.version <= 4):
        out.extend([h.deathmatch, h.respawn, h.fast, h.nomonsters, h.consoleplayer])
    out.extend(h.players_in_game)
    for tic in demo.tics:
        for cmd in tic:
            out.append(cmd.forward & 0xFF)
            out.append(cmd.side & 0xFF)
            if demo.longtics:
                out.append(cmd.turn & 0xFF)
                out.append((cmd.turn >> 8) & 0xFF)
            else:
                out.append((cmd.turn >> 8) & 0xFF)
            out.append(cmd.buttons & 0xFF)
    out.append(DEMO_MARKER)
    return bytes(out)


def quantize_actions(demo, player=0, skip=4, action_set="combat"):
    from vizdoom import Button

    from gemma_doom.actions import (
        ACTION_COMBOS,
        ACTION_COMBOS_DEATHMATCH,
        ACTION_NAMES,
        ACTION_NAMES_DEATHMATCH,
        canonical_combo,
    )

    combat = action_set == "combat"
    lookup = (
        {canonical_combo(c): i for i, c in enumerate(ACTION_COMBOS)}
        if combat
        else {canonical_combo(c): i for i, c in enumerate(ACTION_COMBOS_DEATHMATCH)}
    )
    names = ACTION_NAMES if combat else ACTION_NAMES_DEATHMATCH
    tics = demo.player_tics(player)
    actions = []
    loss = 0
    for i in range(0, len(tics), skip):
        chunk = tics[i : i + skip]
        attack = any(t.attack for t in chunk)
        use = any(t.use for t in chunk)
        forward = any(t.forward >= FORWARD_THRESHOLD for t in chunk)
        backward = any(t.forward <= -FORWARD_THRESHOLD for t in chunk)
        turn = sum(t.turn for t in chunk)
        side = sum(t.side for t in chunk)
        weapon_changes = {t.weapon for t in chunk if t.weapon is not None}

        if not combat and weapon_changes:
            weapon = sorted(weapon_changes)[-1] + 1
            combo = (getattr(Button, f"SELECT_WEAPON{weapon}"),)
        else:
            combo = []
            if turn >= TURN_THRESHOLD:
                combo.append(Button.TURN_LEFT)
            elif turn <= -TURN_THRESHOLD:
                combo.append(Button.TURN_RIGHT)
            if forward:
                combo.append(Button.MOVE_FORWARD)
            if backward:
                if combat:
                    loss += 1
                else:
                    combo.append(Button.MOVE_BACKWARD)
            if combat:
                if abs(side) >= SIDE_THRESHOLD:
                    loss += 1
            else:
                if side >= SIDE_THRESHOLD:
                    combo.append(Button.MOVE_RIGHT)
                elif side <= -SIDE_THRESHOLD:
                    combo.append(Button.MOVE_LEFT)
                if use:
                    combo.append(Button.USE)
            if attack:
                combo.append(Button.ATTACK)
            combo = tuple(combo)

        idx = lookup.get(canonical_combo(combo))
        if idx is None:
            attack_only = tuple(c for c in combo if c in (Button.ATTACK, Button.TURN_LEFT, Button.TURN_RIGHT))
            idx = lookup.get(canonical_combo(attack_only), 0)
            loss += 1
        actions.append(idx)
    return actions, names, loss


def quantize_controls(demo, player=0, skip=4):
    tics = demo.player_tics(player)
    steps = []
    conflicts = 0
    for i in range(0, len(tics), skip):
        chunk = tics[i : i + skip]
        forward = any(t.forward >= FORWARD_THRESHOLD for t in chunk)
        back = any(t.forward <= -FORWARD_THRESHOLD for t in chunk)
        strafe_l = any(t.side <= -SIDE_THRESHOLD for t in chunk)
        strafe_r = any(t.side >= SIDE_THRESHOLD for t in chunk)
        turn = sum(t.turn for t in chunk)
        attack = any(t.attack for t in chunk)
        use = any(t.use for t in chunk)
        weapons = {t.weapon for t in chunk if t.weapon is not None}
        turn_l = turn >= TURN_THRESHOLD
        turn_r = turn <= -TURN_THRESHOLD
        if (forward and back) or (turn_l and turn_r):
            conflicts += 1
        steps.append(
            {
                "forward": forward,
                "back": back,
                "strafe_l": strafe_l,
                "strafe_r": strafe_r,
                "turn_l": turn_l,
                "turn_r": turn_r,
                "attack": attack,
                "use": use,
                "weapon": sorted(weapons)[-1] + 1 if weapons else 0,
            }
        )
    return steps, conflicts


def demo_stats(demo, player=0, skip=4):
    tics = demo.player_tics(player)
    n = max(len(tics), 1)
    return {
        "version": demo.header.version,
        "skill": demo.header.skill,
        "episode": demo.header.episode,
        "map": demo.header.map,
        "players": sum(demo.header.players_in_game),
        "tics": demo.tic_count,
        "seconds": round(demo.duration_seconds, 1),
        "decision_steps": (demo.tic_count + skip - 1) // skip,
        "attack_frac": round(sum(t.attack for t in tics) / n, 3),
        "use_frac": round(sum(t.use for t in tics) / n, 3),
        "forward_frac": round(sum(t.forward > 0 for t in tics) / n, 3),
        "strafe_frac": round(sum(t.side != 0 for t in tics) / n, 3),
        "mean_abs_turn": round(sum(abs(t.turn) for t in tics) / n, 1),
        "weapon_changes": sum(1 for t in tics if t.weapon is not None),
    }


def parse_demo_file(path):
    with open(path, "rb") as f:
        return parse_demo(f.read())
