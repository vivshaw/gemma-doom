from vizdoom import Button

ALL_BUTTONS = [
    Button.MOVE_FORWARD,
    Button.TURN_LEFT,
    Button.TURN_RIGHT,
    Button.ATTACK,
]

ACTION_COMBOS = [
    (),
    (Button.MOVE_FORWARD,),
    (Button.TURN_LEFT,),
    (Button.TURN_RIGHT,),
    (Button.TURN_LEFT, Button.MOVE_FORWARD),
    (Button.TURN_RIGHT, Button.MOVE_FORWARD),
    (Button.ATTACK,),
    (Button.ATTACK, Button.MOVE_FORWARD),
    (Button.ATTACK, Button.TURN_LEFT),
    (Button.ATTACK, Button.TURN_RIGHT),
    (Button.ATTACK, Button.TURN_LEFT, Button.MOVE_FORWARD),
    (Button.ATTACK, Button.TURN_RIGHT, Button.MOVE_FORWARD),
]

ACTION_NAMES = [
    "idle",
    "fwd",
    "tl",
    "tr",
    "tl+fwd",
    "tr+fwd",
    "atk",
    "atk+fwd",
    "atk+tl",
    "atk+tr",
    "atk+tl+fwd",
    "atk+tr+fwd",
]


DEATHMATCH_BUTTONS = [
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

ACTION_COMBOS_DEATHMATCH = [
    (),
    (Button.MOVE_FORWARD,),
    (Button.MOVE_BACKWARD,),
    (Button.MOVE_LEFT,),
    (Button.MOVE_RIGHT,),
    (Button.TURN_LEFT,),
    (Button.TURN_RIGHT,),
    (Button.TURN_LEFT, Button.MOVE_FORWARD),
    (Button.TURN_RIGHT, Button.MOVE_FORWARD),
    (Button.USE,),
    (Button.USE, Button.MOVE_FORWARD),
    (Button.ATTACK,),
    (Button.ATTACK, Button.MOVE_FORWARD),
    (Button.ATTACK, Button.MOVE_BACKWARD),
    (Button.ATTACK, Button.MOVE_LEFT,),
    (Button.ATTACK, Button.MOVE_RIGHT),
    (Button.ATTACK, Button.TURN_LEFT),
    (Button.ATTACK, Button.TURN_RIGHT),
    (Button.SELECT_WEAPON1,),
    (Button.SELECT_WEAPON2,),
    (Button.SELECT_WEAPON3,),
    (Button.SELECT_WEAPON4,),
    (Button.SELECT_WEAPON5,),
    (Button.SELECT_WEAPON6,),
    (Button.SELECT_WEAPON7,),
]

ACTION_NAMES_DEATHMATCH = [
    "idle",
    "fwd",
    "back",
    "strafe_l",
    "strafe_r",
    "tl",
    "tr",
    "tl+fwd",
    "tr+fwd",
    "use",
    "use+fwd",
    "atk",
    "atk+fwd",
    "atk+back",
    "atk+strafe_l",
    "atk+strafe_r",
    "atk+tl",
    "atk+tr",
    "w1",
    "w2",
    "w3",
    "w4",
    "w5",
    "w6",
    "w7",
]

def canonical_combo(combo):
    return tuple(sorted(combo, key=lambda b: b.value))


CANONICAL_COMBAT = {canonical_combo(c): i for i, c in enumerate(ACTION_COMBOS)}
CANONICAL_DEATHMATCH = {canonical_combo(c): i for i, c in enumerate(ACTION_COMBOS_DEATHMATCH)}
