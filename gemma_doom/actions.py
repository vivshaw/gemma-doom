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
