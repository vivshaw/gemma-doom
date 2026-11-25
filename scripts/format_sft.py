import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.sft import format_shards, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_analog")
    parser.add_argument("--out", default="sft")
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--min-steps", type=int, default=16)
    args = parser.parse_args()

    stats = format_shards(args.data, args.out, window=args.window, stride=args.stride, min_steps=args.min_steps)
    print(
        f"{stats['episodes']} episodes ({stats['skipped_short']} skipped as too short) -> "
        f"{stats['train_windows']} train / {stats['val_windows']} val windows "
        f"(window={stats['window']}, stride={stats['stride']})"
    )
    print(f"~{stats['est_tokens_per_window']} tokens/window (estimated, pending Gemma 4 vision/audio rates)")
    print(f"unique action texts: {stats['action_text_unique']}")
    print(f"top: {stats['action_text_top20'][:8]}")

    errors, splits = validate(args.out)
    for split, (n, shards) in splits.items():
        print(f"{split}: {n} windows over {len(shards)} episodes")
    if errors:
        print(f"VALIDATION FAILED: {len(errors)} errors, first: {errors[0]}")
        sys.exit(1)
    print("validation passed (ranges, contexts, action-text round-trip, no split leakage)")


if __name__ == "__main__":
    main()
