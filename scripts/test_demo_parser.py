import sys
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.actions import ACTION_NAMES
from gemma_doom.demos import Demo, DemoHeader, TicCommand, parse_demo, quantize_actions, write_demo


def assert_eq(a, b, msg):
    assert a == b, f"{msg}: {a!r} != {b!r}"


def synth_tic(i):
    return TicCommand(
        forward=[25, 0, -25, 50][i % 4],
        side=[0, 24, -40, 0][i % 4],
        turn=[1280, -2560, 512, 0][i % 4],
        buttons=[0x01, 0x00, 0x02, 0x0B][i % 4],
    )


def roundtrip(version, longtics, players):
    tics = [[synth_tic(i) for _ in range(sum(players))] for i in range(100)]
    header = DemoHeader(
        version=version,
        skill=4,
        episode=1,
        map=1,
        deathmatch=0,
        respawn=0,
        fast=0,
        nomonsters=0,
        consoleplayer=0,
        players_in_game=players,
    )
    demo = Demo(header=header, tics=tics, longtics=longtics)
    data = write_demo(demo)
    reparsed = parse_demo(data)
    assert_eq(reparsed.header.version, version, "version")
    assert_eq(reparsed.header.skill, 4, "skill")
    assert_eq(reparsed.header.players_in_game, players, "players")
    assert_eq(reparsed.tic_count, 100, "tic count")
    for i in range(100):
        for j in range(sum(players)):
            orig, back = demo.tics[i][j], reparsed.tics[i][j]
            assert_eq(back.forward, orig.forward, f"forward @{i},{j}")
            assert_eq(back.side, orig.side, f"side @{i},{j}")
            assert_eq(back.turn, orig.turn, f"turn @{i},{j}")
            assert_eq(back.buttons, orig.buttons, f"buttons @{i},{j}")
    return reparsed


def test_roundtrips():
    roundtrip(109, False, (1, 0, 0, 0))
    roundtrip(109, False, (1, 0, 1, 0))
    roundtrip(111, True, (1, 0, 0, 0))
    roundtrip(2, False, (1, 0, 0, 0))
    print("round-trip PASS (v109 single, v109 2-player, v111 longtics, v2 old)")


def test_marker():
    data = write_demo(
        Demo(
            header=DemoHeader(version=109, skill=3, episode=1, map=1, players_in_game=(1, 0, 0, 0)),
            tics=[[TicCommand(25, 0, 0, 1)] for _ in range(10)],
        )
    )
    padded = data + bytes([0x80, 0x80, 0xFF])
    demo = parse_demo(padded)
    assert_eq(demo.tic_count, 10, "marker stops at first 0x80")
    print("marker handling PASS")


def test_quantize():
    steps = [
        TicCommand(25, 0, 0, 0),
        TicCommand(0, 0, 0, 0),
        TicCommand(0, 0, 1280, 0),
        TicCommand(0, 0, -1280, 1),
        TicCommand(25, 0, 2560, 1),
        TicCommand(0, 24, 0, 0),
        TicCommand(-25, 0, 0, 1),
    ]
    demo = Demo(
        header=DemoHeader(version=109, skill=4, episode=1, map=1, players_in_game=(1, 0, 0, 0)),
        tics=[[t] for t in [cmd for cmd in [step for step in steps] for _ in range(4)]],
    )
    actions, names, loss = quantize_actions(demo, skip=4)
    expected = [names.index(n) for n in ["fwd", "idle", "tl", "atk+tr", "atk+tl+fwd"]]
    assert_eq(actions[:5], expected, "quantized actions")
    assert_eq(actions[5], names.index("idle"), "strafe dropped in combat vocab")
    assert_eq(actions[6], names.index("atk"), "backward dropped, attack kept")
    assert_eq(loss, 2, "loss counter")
    print(f"quantize PASS: {[names[a] for a in actions]} (loss={loss})")


def test_real_demo():
    api = "https://www.doomworld.com/idgames/api/api.php?action=search&query=compet-n+doom2&out=json"
    try:
        with urllib.request.urlopen(api, timeout=15) as r:
            import json

            body = json.load(r)
    except Exception as e:
        print(f"real demo download skipped (api unreachable: {e})")
        return
    files = body.get("content", {}).get("file", [])
    if isinstance(files, dict):
        files = [files]
    candidates = [f for f in files if f.get("filename", "").lower().endswith(".zip")]
    if not candidates:
        print("real demo download skipped (no zip results)")
        return
    f = candidates[0]
    print(f"downloading {f['title']} ({f['filename']}) from {f['url']}")
    try:
        with urllib.request.urlopen(f["url"], timeout=30) as r:
            blob = r.read()
    except Exception as e:
        print(f"real demo download skipped ({e})")
        return
    zf = zipfile.ZipFile(BytesIO(blob))
    lmps = [n for n in zf.namelist() if n.lower().endswith(".lmp")]
    txts = [n for n in zf.namelist() if n.lower().endswith(".txt")]
    print(f"zip contents: {len(lmps)} lmp, {len(txts)} txt")
    for name in lmps[:3]:
        demo = parse_demo(zf.read(name))
        actions, names, loss = quantize_actions(demo, skip=4)
        from collections import Counter

        hist = Counter(names[a] for a in actions)
        print(f"  {name}: version={demo.header.version} map={demo.header.map} "
              f"tics={demo.tic_count} ({demo.duration_seconds:.0f}s) steps={len(actions)} loss={loss}")
        print(f"    top actions: {hist.most_common(6)}")
    print("real demo parse PASS")


if __name__ == "__main__":
    test_roundtrips()
    test_marker()
    test_quantize()
    test_real_demo()
    print("\ndemo parser tests passed")
