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
- **Action**: one discrete combo from `gemma_doom/actions.py` (10 combat combos now; 25-entry deathmatch set ready).

Context budget estimate for E4B: ~200-400 tokens/step, window of 16-32 steps -> 4-15k tokens. Fits.

## LM policy design (Phase 1+)

The context is one long autoregressive episode transcript, env-in-loop (ReAct pattern — env returns get appended, KV cache grows monotonically):

```
<|obs|>[image][audio]hp=83 ammo=48 kills=1 tic=112/300<|act|><a_atk_fwd><|obs|>...
```

- **Output head = the LM head itself**: ~10-25 new action tokens appended to the vocab (readable names for episode dumps). SFT is next-token CE on the action token; RL log-probs and entropy come straight from the softmax, so RLHF tooling (vLLM logprobs, sampling, LoRA weight swaps) works unchanged.
- **Logit-mask to the action-token subset** during rollouts and logprob computation: no text parsing, no NOOP fallback path.
- **One decode token per decision step** (~300 obs tokens prefilled in parallel). Fully autoregressive *across the episode*: `p(a_t)` conditions on all prior obs and actions, which is the state/memory. Decode length only grows if we add CoT/scratchpad later.
- **PPO** adds a small value side-head on the final hidden state; **GRPO needs none** (policy = pure LM, group-relative advantages).
- **LoRA-first**: rank 64-128 on LM layers + fully trainable modality projectors (Doom frames are far OOD for a web-trained vision encoder; projector adaptation is where grounding gets bought). Escalate to full FT only if BC plateaus or RL must move far from the init (try rank 128 first). LoRA also keeps trainer<->rollout weight syncs cheap and preserves base modality skills for the +/- text/audio ablations. MLX LoRA on the M5 Max for pipeline smoke tests; rented GPU for real runs.

## Plan

| Phase | Deliverable | Gate |
|---|---|---|
| 0 | Harness, obs/action spec, CNN PPO baseline | DONE: PPO solves `simpler_basic` (~36k steps) and `basic` moving-target aiming (~450k steps); eval 10/10 kills on both, GIFs in `renders/` |
| 1 | Demo replay pipeline + .lmp tic parser, SFT E4B (LoRA) on (obs -> action) | Held-out action acc >> majority; imitation rollouts beat random |
| 2 | RL (PPO/GRPO) from SFT init on scenario ladder | Beats SFT init; modality ablations (+/- text, +/- audio) |
| 3 | Full doom2 maps (train 01-15, test 16+), deathmatch vs built-in bots | Generalization; frag rate |
| 4 | Realtime ladder (see below) | Rung-by-rung gates |

## Phase 4: the realtime ladder

Training never needs realtime (sync mode). This phase is about *playing live*:

1. **Playback "realtime"** (free, works today): record a trained policy's episode in sync mode, replay frames at game speed. `scripts/eval_checkpoint.py` GIFs already render at tic-accurate duration.
2. **True realtime serving**: the context is append-only within an episode, so hold a persistent KV-cache session per env (vLLM/SGLang prefix caching) and each decision step prefills only the new obs tokens (~300) + decodes 1 action token. Budget: 114ms/step at skip=4 (8.75 decisions/sec), 227ms at skip=8. Achievable on one GPU or the M5 Max via MLX with quantized weights. Gate: sustained >= 4.4 decisions/sec wall-clock with obs token budget <= ~350/step.
   - **The real constraint is context growth**: ~300 tokens/step x 8.75 Hz = ~2.6k tokens/sec of game time; a 32k window fills in ~12 seconds. Needs a sliding window (drop oldest steps) or a compressed memory token.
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

## Verified on this machine (ViZDoom 1.3.3, macOS arm64)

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

- Corpus: DSDA archive (speedruns), Compet-N (classic), co-op/multiplayer demos, TAS. All need their source WADs.
- `.lmp` ticcmd: buttons bitfield + signed forwardmove/sidemove/angleturn deltas, 35Hz; quantize deltas into our combo vocab.
- Record fresh demos too: humans play via any port (demo = input log), or generate bot deathmatches in ViZDoom multiplayer.
- Aux SFT loss idea: predict HUD numbers from the frame alone (visual grounding).
