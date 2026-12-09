# gemma-doom

Teach a small multimodal LM (Gemma 4 E4B: text + vision + audio) to play Doom via demo SFT + RL.

## Why Doom

- ViZDoom gives a free harness: headless, deterministic stepping (no realtime), 7000 steps/s, screen + **audio** + depth/labels buffers, HUD game variables, in-game messages, save/load state, built-in bots, scenario reward scripting.
- Doom demo files (`.lmp`) record the **actual tic commands** (buttons + move/turn deltas at 35Hz), so 20+ years of human runs (DSDA, Compet-N, co-op, TAS) are an exact (obs, action) corpus — no pseudo-labeling, unlike Minecraft's VPT.
- Cheap dense RL, audio is genuinely informative (Doom pans sounds in stereo; essentially no prior work does audio-conditioned Doom RL).

## Observation / action spec (per decision step)

Doom runs 35 tics/sec; the agent acts every `skip=4` tics (~8.8 decisions/sec, roughly human cadence).

- **Frame**: RGB24 at end of the step (160x120 default).
- **Audio**: stereo int16 window covering the previous step's tics (5040x2 @ 44.1kHz with skip=4; resample to 16kHz mono at the LM stage).
- **Text status**: privileged HUD line from game vars, e.g. `hp=83 armor=0 wpn=2 ammo=48 kills=1 items=0 secrets=0 dmg_out=12 dmg_in=0 tic=112/300`.
- **Action**: per-step control surface for the LM (8 binaries + weapon slot, see "LM policy design"); the flat combo vocababs (12 combat / 25 deathmatch) remain for the CNN baseline and env replay tooling.

Context budget estimate for E4B: ~200-400 tokens/step, window of 16-32 steps -> 4-15k tokens. Fits.

## LM policy design (Phase 1+)

The context is one long autoregressive episode transcript, env-in-loop (ReAct pattern - env returns get appended, KV cache grows monotonically):

```
<|obs|>[image][audio]hp=83 ammo=48 kills=1 tic=112/300<|act|>fwd+tl+atk<|obs|>...
```

- **Output head: a per-control surface (side head on the trunk), not action tokens.** 8 sigmoid neurons (forward, back, strafe_l, strafe_r, turn_l, turn_r, attack, use) + one 8-way weapon softmax (none + w1-w7). Rationale, validated on the demo corpus:
  - Human Doom input is compositional 3-DOF: ~39% of demo steps hold 2+ simultaneous controls (strafe-running). Flat combo vocabs leak ~30% of steps; the per-control head has exact coverage by construction (conflict rate on the corpus: 0.01%).
  - SFT = BCE on sigmoids + CE on the weapon slot. RL = factored Bernoulli x categorical policy (log-prob and entropy are sums - the same multi-binary head the original ViZDoom A2C used).
  - **Zero decode tokens per decision step**: emission reads the trunk after the obs prefill. Realtime at skip=4 (114ms budget) becomes trivial; the only sequential cost is the prefill itself.
  - Past actions stay in the transcript as plain text (`<|act|>fwd+tl+atk`), so the policy conditions on its own action history and the episode stays one growing AR sequence. No vocab surgery at all.
  - Trade-offs: the model doesn't "speak" actions (no vLLM-logprob reuse for RL - fine, we own the rollout loop), and CoT, if added later, works by emitting thought tokens before the head reads the trunk.
  - Future upgrade: continuous turn/strafe regression outputs (ViZDoom buttons accept analog values) -> mouse-precision aiming.
- **PPO** adds a value head next to the control surface; **GRPO needs none** (group-relative advantages from parallel rollouts).
- **LoRA-first**: rank 64-128 on LM layers + fully trainable modality projectors (Doom frames are far OOD for a web-trained vision encoder; projector adaptation is where grounding gets bought). Escalate to full FT only if BC plateaus or RL must move far from the init (try rank 128 first). LoRA also keeps trainer<->rollout weight syncs cheap and preserves base modality skills for the +/- text/audio ablations. MLX LoRA on the M5 Max for pipeline smoke tests; rented GPU for real runs.

## Plan

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Harness, obs/action spec, CNN PPO baseline | DONE: PPO solves `simpler_basic` (~36k steps) and `basic` moving-target aiming (~450k steps); eval 10/10 kills on both, GIFs in `renders/` |
| 1 | Demo replay pipeline + .lmp tic parser, SFT E4B (LoRA) on (obs -> action) | Held-out action acc >> majority; imitation rollouts beat random |
| 2 | RL (PPO/GRPO) from SFT init on scenario ladder. **Prereq: batched rollout serving** (Phase 4's stack, 32-64 parallel ViZDoom envs against one policy server - naive single-env RL at ~2s/step is ~555 GPU-h/run; batched is ~15-30 GPU-h) | Beats SFT init; modality ablations (+/- text, +/- audio) |
| 3 | Full doom2 maps (train 01-15, test 16+), deathmatch vs bots. Full-level RL is the expensive phase (hundreds of GPU-h post-farm); cheaper variant = scenario-RL transfer + level-scale eval | Generalization; frag rate |
| 4 | Realtime ladder (see below) | Rung-by-rung gates |

## Phase 2: RL and the rollout farm

RL needs ~1M+ env steps; naive single-env rollouts at ~2s/step (batch-1 forward, serial CPU prep, no KV reuse) cost ~555 GPU-h/run. The prerequisite is a **batched rollout serving stack**: 32-64 headless ViZDoom instances (cheap: tens of MB, thousands of tics/s) querying one policy server - batched forwards amortize the 16GB weight read, incremental KV (Phase 4's context design) cuts per-step prefill from 5.4k to ~350 tokens, and scenario RL can use shorter windows (8 steps). Together: ~15-30 GPU-h per Phase 2 run. Phase 4's realtime demo reuses this same server at single-env fan-out under latency budgets.

## Phase 4: the realtime ladder

Playing *live* (reuses the Phase 2 rollout serving stack at single-env fan-out):

1. **Playback "realtime"** (free, works today): record a trained policy's episode in sync mode, replay frames at game speed. `scripts/play_ppo_cnn.py` GIFs already render at tic-accurate duration.
2. **True realtime serving**: each decision step prefills only the new obs tokens (~300) + reads the control head - budget 114ms/step at skip=4 (8.75 decisions/sec), 227ms at skip=8. Achievable on one GPU or the M5 Max via MLX with quantized weights. Gate: sustained >= 4.4 decisions/sec wall-clock with obs token budget <= ~350/step.
   - **The real constraint is context semantics, not just growth** (~2.6k tokens/sec of game time). KV caches are exactly valid only for strictly append-only contexts: with full-causal attention, evicting old tokens leaves stale query vectors in the retained region (each token's hidden state was computed attending to the evicted keys), so a sliding window + cache eviction is NOT equivalent to recomputing the fresh 16-step window. And a growing context is out-of-distribution for a model trained on fixed 16-step windows. Honest options for Phase 4: (a) train with longer/growing contexts or a compressed memory token so serving matches training, (b) recompute the 16-step window per step and optimize only the CPU side (processor/tower feature reuse), (c) accept cache-eviction as an approximation and *measure* the prediction drift vs fresh recompute on a trained model before trusting it.
   - Levers: fewer vision tokens (low-res frames), audio every k-th step only, terse status line, skip=8.
3. **Human-vs-agent deathmatch** (stretch goal): true realtime + ViZDoom async multiplayer mode, agent joins as a networked PLAYER. Gate: a human actually dueling it.

Rung 1 applies to any policy (even the CNN baseline); rungs 2-3 are LM-specific.

Scenario ladder: basic -> deadly_corridor -> defend_the_center -> health_gathering -> my_way_home -> deathmatch.

## Quickstart

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
.venv/bin/python scripts/smoke_test.py
.venv/bin/python -m gemma_doom.baselines.ppo_cnn --scenario basic --total-steps 200000
```

Smoke test writes frames + wavs to `renders/` for eyeballing. PPO writes checkpoints to `checkpoints/`.

For full-map scenarios (Phase 3), drop a purchased `doom2.wad` in the repo root (gitignored) and pass `doom_game_path`; bundled scenarios use their own tiny WADs, no purchase needed.

## Measured: Gemma 4 E4B-it (MPS bf16, transformers)

- Processor: `Gemma4Processor(text, images, audio, videos)`; raw-text media markers: the 9-char image marker (both pipes) and `<|audio|>`; media token ids: image=258880, audio=258881 (runs expanded by the processor).
- **266 image tokens per frame, invariant to resolution** (160x120, 320x240, 640x480 all identical) - 320x240 frames are free quality.
- **25 audio tokens per second of 16kHz mono, linear** - per-step 114ms windows (3 tokens) are information-free, so the loader emits trailing ~1s of audio per step (~25 tokens). Full 16-step window = 5,411 tokens (~340/step).
- Status line ~43 tokens, action text ~6 tokens.
- Model (16GB, ~8B raw) loads to MPS in 5.2s; forward pass ~1,300 tok/s on MPS (5.1k-token window in ~4s) - rented CUDA will clear the Phase 4 realtime budgets; MPS alone is marginal at skip=8.
- Training transcript: past steps render `[image][audio]status<|act|>action_text`; the target step ends on its obs tokens (no action token) - the per-control head reads the trunk's final hidden state. Output includes the KV cache (`cache`), so append-only serving works.
- One cache gotcha: an aborted xet download leaves a dangling blob symlink that `snapshot_download` then silently "completes" without bytes - delete the dangling `blobs/*` symlink and re-download if weights are missing.

## Verified on this machine (ViZDoom 1.3.3, macOS arm64)

- **Phase 1 mechanism works**: vanilla .lmp -> parse -> quantize -> self-replay through DoomEnv (movement, firing, turning, audio all asserted). Engine-level vanilla demo playback is rejected, self-replay is the design.
- Vanilla demo format round-trips: v109 single + 2-player, v111 longtics, v2 old, 0x80 marker handling.

- Audio buffer works natively: per-tic `(1260, 2)` int16 stereo @ 44.1kHz (= 44100/35). `SamplingRate` enum only supports 11025/22050/44100 -> resample yourself for 16kHz.
- Per-tic stepping via `set_action` + `advance_action(1, True)` accumulates exact audio windows during frame-skip.
- `save`/`load` game states exist but restore is **not byte-identical** (episode_time and screen differ). PPO doesn't care; GRPO-style state branching needs a determinism audit first.
- Built-in shaped rewards: `set_kill_reward`, `set_frag_reward`, `set_damage_made_reward`, `set_hit_reward`, `set_item_reward`, `set_map_exit_reward`, etc.
- `get_audio_sampling_rate()` returns a plain int (not the enum).
- **"basic" is a moving-target aiming task**: the enemy is a Cacodemon at doom_skill 5 that wanders (screen x 203 -> 79 in one episode); attack-only never hits it. Killing it ends the episode and nets ~+100 total (~+90 after living penalties). A label-aiming bot (turn until centered, then shoot) solves it, so the action vocab suffices. Expect PPO to need a few hundred k steps here.
- `simpler_basic` (stationary target) is the fast sanity gate: PPO solves it in ~36k steps (mean return +85).
- The labels buffer (`set_labels_buffer_enabled`) names on-screen objects with positions (e.g. `Cacodemon x=203 y=110`) - excellent for debugging, reward shaping, and privileged text later. `state.objects` and `state.sectors` also available.

## Open questions

- Gemma 4 E4B audio tokenization rate + context ceiling (drives obs budget; measure before Phase 1 data generation).
- Demo desync rate: vanilla demos replayed on ViZDoom's ZDoom engine on stock maps (validate by end-state comparison; fallback = replay-and-capture in a Boom-compatible port, or record fresh demos in-engine).
- Whether `DAMAGECOUNT`/`DAMAGE_TAKEN` semantics match the labels used in the status line.

## Phase 1 notes (teacher data)

**Pipeline (working end-to-end): demo zip -> parse -> quantize -> ANALOG self-replay -> sharded dataset.**

- Corpus acquisition: bulk-fetch via DSDA's public API (`/api/demos?wad=doom2&...` - direct zip URLs, no Cloudflare; engine-regex prefilter for vanilla, parse-validate on arrival; the fetch script is kept out of the repo).
- `scripts/build_dataset.py` -> `gemma_doom/dataset.py`: replays every demo in `demos/` per-tic with **analog delta buttons** on `doom2.wad`, saving per-step records to `data/*.npz`: frames (320x240 RGB), audio windows (int16 stereo), status lines, per-control labels (8 bools + weapon slot), tics, and meta (integrity, end reason, kills).
- **Analog replay calibration (measured, ViZDoom 1.3.3)**: `MOVE_FORWARD_BACKWARD_DELTA`/`MOVE_LEFT_RIGHT_DELTA` take vanilla usercmd units 1:1 (25=walk, 50=run, 40=strafe; max values 50/40). `TURN_LEFT_RIGHT_DELTA` needs `value = vanilla_angleturn x 1.5368` with max value ~50340 (default max 0 causes a weird deadzone - always set max values for delta buttons). Labels stay quantized binaries; obs come from the faithful analog trajectory.
- Corpus so far: 21 vanilla demos (13 fetched via API + 8 by hand), 2.7 h of gameplay -> **14,467 recorded decision steps**, deterministic/reproducible (verified frame-identical across runs). Integrity: short speedruns 100%, long 1994-era UV max demos 1-44% - deaths are genuine ZDoom-vs-vanilla divergence compounding in combat (not a bug; keep prefixes, fetch more demos).
- ViZDoom's engine **rejects vanilla .lmp playback** (`-playdemo` -> "Cannot play non-ViZDoom demos"), hence self-replay: obs and dynamics come from the exact engine the RL policy will face.
- Vanilla .lmp format (verified against chocolate-doom source, round-trip tested in `scripts/test_demo_parser.py`): 13-byte header (version/skill/episode/map + deathmatch/respawn/fast/nomonsters/consoleplayer + 4x playeringame), then per tic per active player: `forwardmove(signed), sidemove(signed), angleturn(1 byte <<8, 2 bytes for longtics v111), buttons`. `0x80` byte ends the stream. Buttons: attack=0x01, use=0x02, change=0x04, weapon = bits 3-5. Turn units: positive = left, 1280 = fast keyboard turn. Demo header skill is 0-4; ViZDoom `set_doom_skill` is 1-indexed (skill set = skill-1), so pass skill+1.
- `gemma_doom/demos.py`: parser (vanilla versions 0-4/100-111 only; Boom-format demos later), `quantize_controls` (multi-hot + weapon slot; thresholds forward >= 12, turn >= 512/step, strafe >= 12), `quantize_actions` (combo-vocab variant for the CNN baseline), stats, writer.
- `scripts/test_demo_replay.py`: end-to-end pipeline check (synthetic demo file -> parse -> quantize -> DoomEnv replay with movement/fire/turn/audio asserted).
- **SFT data + eval harness (model-agnostic)**: `scripts/format_sft.py` -> `sft/{train,val}.jsonl` window records (16-step context, episode-level split, 13,371 train / 781 val). `gemma_doom/loader.py` materializes windows (frames, 16kHz mono audio, statuses, past-action texts, ablation flags: full/no_text/no_audio/video_only). `gemma_doom/eval.py` + `scripts/eval_baselines.py`: action metrics (exact-match + per-control precision/recall) and imitation rollouts through the analog env with any `policy(window) -> (controls, weapon)` callable.
- **Phase 1 gate numbers (established)**: majority all-idle = 29.8% exact match (0 recall on all controls); MAP01 UV rollouts: idle 0 kills/timeout, forward dies ~190 steps, random-at-corpus-rates 4.3 kills/timeout. SFT must beat exact-match AND show real per-control recall; rollouts must beat random.
- **SFT trainer (smoke-verified on M5 Max)**: `gemma_doom/model.py` - `GemmaDoomPolicy`: frozen base + LoRA (rank 64, regex-targeted to the language-model stack only, 139.5M trainable = 1.7% of 8.08B) + control/weapon heads (2-layer MLP on the final hidden state, fp32). `scripts/train_sft.py`: AdamW + grad accumulation + periodic eval + checkpointing (adapter + heads). Smoke (30 steps, K=8 windows, MPS): loss 1.59 -> 0.30 over 15 updates (= the class-prior floor; exact-match still at majority as expected at that scale). **Speed reality: MPS is ~5s/step at K=8, 60-90s at K=16 - real training is a rented-GPU job** (`scripts/train_sft.py --steps 2000+`, the loop is device-agnostic).
- Aux SFT loss idea: predict HUD numbers from the frame alone (visual grounding; `image_outputs` pooler is the hook).
- Corpus: DSDA archive (speedruns), Compet-N (classic vanilla format - the parser-ready subset), co-op demos. doomworld.com and its API are behind Cloudflare (blocks scripted download) - grab zips manually or find a mirror; drop into a `demos/` dir. Replaying doom2.wad demos needs the user's `doom2.wad` + map/skill from the demo header.
- Aux SFT loss idea: predict HUD numbers from the frame alone (visual grounding).

## Corpus plan

Target: **Doom 2 vanilla-format demo packs** (DSDA / Compet-N) with combat-rich runs — the RL target is Doom 2 only. Acquisition: doomworld/idgames is Cloudflare-walled against scripts, so download packs by browser from dsdarchive.com, drop zips in `demos/`, extract, parse.

`doom2.wad` (pristine v1.9, 14,604,584 bytes, from the GOG bundle's `dosdoom/base/doom2/DOOM2.WAD`) is in the repo root and verified in ViZDoom: MAP01 loads, renders, fires, and reports game vars. The GOG bundle also carries TNT/Plutonia/Master Levels/`iddm1` — future held-out-eval fodder, all doom2-engine. Replaying demos uses `doom_game_path` + map/skill from the demo header.

The parser, per-control quantizer, and replay loop were validated end-to-end on a 96-demo Doom 1 pack (later removed): 96/96 parsed clean, 0.01% control conflicts, and the corpus profile that motivated the per-control head (~39% of steps hold 2+ simultaneous controls; flat combo vocababs leak ~30%).
