import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gemma_doom.loader import SHARD_ARRAYS


def npy_dir_for(shard_path):
    return Path(str(shard_path) + ".d")


def materialize_shard(shard_path):
    out_dir = npy_dir_for(shard_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(shard_path, allow_pickle=False)
    for key in SHARD_ARRAYS:
        np.save(out_dir / f"{key}.npy", z[key])
    return out_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_analog")
    args = parser.parse_args()

    shards = sorted(Path(args.data).glob("*.npz"))
    if not shards:
        sys.exit(f"no shards in {args.data}")
    for shard in shards:
        out = materialize_shard(shard)
        size = sum(f.stat().st_size for f in out.glob("*.npy"))
        print(f"{shard.name:40s} -> {out.name}/ ({size/1e6:7.1f} MB)", flush=True)
    print(f"materialized {len(shards)} shards")


if __name__ == "__main__":
    main()
