#!/bin/bash
# deploy code to the pod: pulls origin/main into /workspace/gemma-doom
# (gitignored data - shards, sft, wads, runs - survives the hard reset)
set -e
cd /workspace/gemma-doom
if [ ! -d .git ]; then
  git init -q
  git remote add origin "https://$(cat /workspace/.gh_token)@github.com/vivshaw/gemma-doom.git"
fi
git fetch -q origin
git reset --hard origin/main -q
git clean -qfd -e data_analog -e sft -e sft_w8 -e demos -e doom2.wad -e _vizdoom.ini -e checkpoints -e renders
echo "deployed commit: $(git rev-parse --short HEAD) ($(git log -1 --format=%s))"
