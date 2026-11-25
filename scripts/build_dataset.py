import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.dataset import build_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demos", default="demos")
    parser.add_argument("--out", default="data")
    parser.add_argument("--wad", default="doom2.wad")
    parser.add_argument("--skip", type=int, default=4)
    args = parser.parse_args()

    wad = Path(args.wad).resolve()
    if not wad.exists():
        sys.exit(f"missing {wad} - drop doom2.wad in the repo root")
    build_all(args.demos, args.out, str(wad), skip=args.skip)


if __name__ == "__main__":
    main()
