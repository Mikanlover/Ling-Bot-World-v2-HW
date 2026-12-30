# Storm Rider

**Authors:** Wang SiYuan (122020184), NOUVEAU Remi (326040016), Li Jiachen (326040013)

A closed-loop dragon-riding game built around the LingBot-World 2.0 (1.3B) real-time world model.

Ride a dragon along a winding course: fly through at least 7 of 12 rings (1.2× larger hoops), dodge or shoot the orbs.
A storm breaks after ring 4, and climbing high during the storm calls down thunder. After the last
ring a glowing landing zone appears beside the course: descend into it to land and end the run.
Entering the zone starts a hands-off AI landing cutscene (the player loses control, the 2D rider
overlay is hidden, and the world model generates a front view of the dragon's face through the
staged prompts `landing` → `landing_touch` → `landed`).
The AI model draws the far landscape; we draw the dragon, rings, enemies, light effects, rain,
lightning and HUD at 60 FPS and composite them over the neural stream.

**Local mode** uses `FakeFeed`: a photographic lake plate with the engine's published timing and the
same frame/pose contract, so the whole game runs on the laptop without a GPU (the dragon is the 2D
cutout overlay).
**Live mode** reads frames from the real LingBot-World engine on the RTX 5090 and seeds it with
`assets/seed_dragon/`: our dragon cutout composited onto the lake seed, plus a dragon prompt in the
style of the upstream repo's `examples/05` dragon scene (`tools/make_dragon_seed.py` rebuilds it).
The model therefore generates and animates the dragon itself, and the 2D rider/dragon foreground
overlay is hidden (`game.ai_dragon`). Pass `--seed-dir assets/seed` to use the old landscape-only
seed and 2D dragon overlay instead.

## Run locally (no GPU)

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python main.py                  # play
.venv/bin/python main.py --demo shots     # no window, autopilot, saves screenshots
.venv/bin/python lag_study.py             # lag simulation, no GPU
.venv/bin/pip install pytest && .venv/bin/python -m pytest tests
```

Controls: like riding a dragon. **W/S** speed up / slow down, **Shift** sprint (full speed alone, W+Shift max sprint), **A/D** side-slip left / right,
**Q/E** bank left / right, **mouse** looks (yaw / pitch, captured relative pointer).
Space fires, R restarts, F1 toggles telemetry, F2 toggles the latency-hiding warp, Esc quits.

`--demo` also accepts `--shots 5,15,30,45,57` and `--seconds 70`; a run lasts ~56 s at cruise speed
(faster on full throttle, longer if you slow down).

## Model weights layout (not committed)

AI weights are ignored by Git (`weights/`, `*.safetensors`, `*.pth`, `*.ckpt`, model caches) and
must be placed in the repository under `weights/`:

```text
weights/
├── lingbot-world-v2-1.3b-causal-fast/     # 1.3B causal-fast DiT
└── lingbot-world-v2-14b-causal-fast/      # shared T5 encoder, Wan VAE, config, tokenizer
```

Download them with `HF_TOKEN=hf_... ./setup.sh` from the repository root, or copy an existing
`weights/` folder there. For `storm-rider/play_live.py` you can also keep them elsewhere and
pass `--ckpt-dir` / `--assets-dir`. The optional depth model
(`depth-anything/Depth-Anything-V2-Small-hf`) downloads into the Hugging Face cache by default;
override with `STORM_DEPTH_MODEL=/path/to/local/model` (or disable with `STORM_DEPTH=0`).

## Run live on the RTX 5090

Use the engine's `.venv` (it already has torch, pygame and the model dependencies); add ModernGL
to it once. The prompt-switch hooks are already applied to `lingbot/pipelines/lingbot_world.py`
on this branch.

```bash
# from the repository root (the folder containing lingbot/ and storm-rider/)
.venv/bin/pip install moderngl

# play on the 5090 (first start compiles ~2.5 min, later ~35 s)
.venv/bin/python storm-rider/play_live.py

# 2+ minute stability run without a window (autopilot, auto-restart between runs)
.venv/bin/python storm-rider/play_live.py --headless 130 --loop --timing-tsv /tmp/storm_live.tsv
```

### Faster generation (trade background quality for speed)

Two live-mode flags reduce the model cost without changing the 1280×714 game window, HUD, 3D
rings/orbs or the 16-frame chunk cadence:

```bash
# fewer pixels: output drops from 832x464 to 496x272 (area 0.36x), attention/DiT tokens shrink
.venv/bin/python storm-rider/play_live.py --render-scale 0.6

# fewer denoising passes per chunk (4 is the default distilled schedule; 3 or 2 are faster)
.venv/bin/python storm-rider/play_live.py --denoise-steps 2

# both together: lowest latency / highest throughput, lowest background quality
.venv/bin/python storm-rider/play_live.py --render-scale 0.6 --denoise-steps 2
```

`--render-scale` multiplies the model's `max_area` by its square (0.75 → 624×352, 0.6 →
496×272, 0.5 → 416×224). The game camera intrinsics, renderer frame texture and projection are
updated to the chosen output size automatically. `--denoise-steps` selects indices from the
distilled 4-step schedule (4: 0/250/500/750, 3: 0/375/750, 2: 0/750). The default
`--render-scale 1.0 --denoise-steps 4` remains the reference path for the report and final
recording; because the 1.3B fast model was distilled for 4 steps, fewer steps can change
background detail/stability and should be checked visually.

The live launcher uses the lake scene (`examples/03`) as the first frame, plans camera poses with
the same `PosePlanner` as the local prototype, and tags every generated frame with the rotation it
was drawn for. If a seed image other than 16:9 is used, the engine output size changes and
`camera.py` must be adapted.

## Files

| File | Contents |
|---|---|
| `camera.py` | SE(3) poses, pinhole and OpenGL projection, warp homography, course and free-flight dragon physics |
| `feed.py` | frame buffer, pose planner, event normalization, local photographic fake feed |
| `engine_feed.py` | bridge to the real engine: pose/composite providers, prompt library, plan→frame tag, consumer thread |
| `game.py` | rules, no graphics |
| `render.py` | background warp + depth-aware occlusion, 3D rings/enemies, additive light sprites, photographic dragon layers, post shaders, HUD |
| `depth.py` | optional monocular depth (Depth Anything V2 Small) for depth-aware compositing in AI-dragon mode |
| `play_live.py` | live window / headless launcher for the 5090 |
| `main.py` | local window and `--demo` autopilot |
| `lag_study.py` | simulated latency-hiding study (no GPU) |
| `tools/make_assets.py` | rebuilds `assets/` from the engine's example images |
| `tools/make_dragon_seed.py` | composites our dragon onto the lake seed and writes the AI-dragon seed + prompt |
| `patches/engine_prompt_switch.patch` | adds pre-encoded prompt switching + composite input hooks to `lingbot_world.py` |
| `tests/` | camera, game, buffer, pose-provider and engine-bridge tests (CPU) |

## Composite inputs (mid-session prompt + camera actions)

The engine patch adds two runtime hooks to `LingBotWorldPipeline`:

- `preencode_prompts` + `prompt_provider(chunk_id)`: prompts are T5-encoded once before the
  rollout; changing the returned prompt swaps the cross-attention K/V cache at a chunk boundary
  without restarting the world. A prompt that was encoded on disk in an earlier session can be
  reloaded from the disk cache without loading T5 in the live loop.
- `composite_input_provider(chunk_id, n_latents)`: one call per chunk returns optional `prompt`
  and `poses` together, so a prompt change and a camera action land on the same chunk (the
  local equivalent of the realtime server's `composite_input` event). `pose_provider` and
  `prompt_provider` remain as fallbacks.

Storm Rider emits composite events from `game.py` and routes them through the feed at the next
chunk boundary:

- ring 4 → `prompt:storm` (weather changes to a thunderstorm)
- ascend above the storm cloud deck (height above the course rail ≥ 2.4 while the storm is active) →
  `thunder` prompt + current camera action (one chunk)
- after the last ring (need ≥ 5 passed) → a landing zone is marked; descend into it →
  an AI-directed landing cutscene starts (4 s): player steering/firing is ignored, the camera
  position is locked where the landing started (no forward motion; the engine's pose planner
  freezes too) while the view pitches down then levels out, the rider foreground is hidden, and the
  pre-encoded `landing`, `landing_touch`, `landed` prompts are consumed one stage per chunk for
  a front-facing dragon-face landing. The run ends as a win when the sequence finishes.
  Missing the zone ends the run as a loss.

`EngineFeed.apply_input` accepts the realtime-server-like payload
`{"input_types": ["prompt", "camera_actions"], "prompt": "thunder",
  "camera_actions": {"steer": [throttle, strafe, roll, yaw_rate, pitch_rate], "chunks": n}}`
(the `steer` vector is the 6-DoF control tuple the pose planner rolls forward; a legacy 2-element
pair is padded with zeros) plus the shorter `{"prompt": ..., "steer": ...}` form and plain
`"prompt:name"` strings. Both inputs are queued together and applied atomically on the next chunk.

## Camera and latency hiding

The AI view arrives about 1.4 s after input. The course is precomputed, so `PosePlanner` predicts the
view the rider will have when each chunk is shown; each frame stores the rotation `R` it was drawn
for. The background shader warps the frame to the live camera with the pure-rotation homography

    H = K_now R_frame^T R_now K_frame^-1

and a 1.3× zoom leaves a spare border. The dragon cutout moves immediately with the stick, masking
the wait visually.

Lag simulation (`lag_study.py`, 0.98 s chunk, 1.38 s input→AI frame delay). The dragon now flies on
all six degrees of freedom, so the table sweeps the mouse look rate (the planner dead-reckons the
held controls over the latency; roll, throttle and side-slip are held at a constant rate in the
planner too):

| Mouse look rate | Predicting poses | Mean part of screen the AI frame misses |
|---|---|---|
| 0 deg/s (throttle/slip/bank only) | yes | 5.2 % |
| 10 deg/s | yes | 8.8 % |
| 25 deg/s | yes | 18.3 % |
| 40 deg/s | yes | 27.3 % |

The numbers above are for a player who reverses direction every 0.4-2 s, which no predictor can
follow. A steady hold is predicted almost exactly: yaw 30 deg/s, pitch 25 deg/s and roll 45 deg/s
each leave 0.0 % of the screen uncovered (zoom 1.3, prediction on).

## Graphics / CG integration

- **SE(3) camera kinematics**: OpenCV-convention camera-to-world poses with full yaw/pitch/roll,
  per-latent framewise relative poses fed to the model; six-DoF dragon flight (throttle along the
  nose, side-slip, bank, mouse look) with first-order speed and slip response.
- **Pose prediction + homography**: predicts the future view and warps each neural frame to the
  live camera, with a zoom border.
- **Hybrid compositing**: photographic dragon cutout (three alpha layers extracted from the
  example still with traced masks + GrabCut) composited over the neural stream; parallax/bank
  responds to input immediately.
- **Low-latency single AI dragon**: live AI-dragon mode draws exactly one generated frame with the
  native unzoomed intrinsics and warps it only by the residual rotation between the predicted
  frame pose and the live mouse camera. With good prediction the warp is identity (no resampling
  blur or zoom); quick mouse movement turns immediately without creating a second dragon because
  nothing is composited on top. No dragon mask is used: a monocular depth map (Depth Anything V2
  Small, `depth.py`) is estimated per chunk by a background worker and written into the depth
  buffer by the background pass, so rings/orbs behind the AI dragon are depth-tested while the
  RGB frame and depth map warp together with the same residual homography (this stays aligned
  during mouse look and bank/roll). Set `STORM_DEPTH=0` to disable and fall back to drawing game
  content over the dragon. A Catmull-Rom bicubic sampler sharpens the warped background during
  vertical/horizontal mouse turns, and a mild unsharp mask counters the 832×464 upscale. The
  frame buffer prefills only 2 frames (instead of 4) to keep input latency lower. The landing end
  card freezes the last AI frame.
- **Light sprites**: procedural additive billboards for orbs, fireballs and explosions instead of
  opaque primitives.
- **GLSL post pipeline**: storm desaturation, rain streaks, lightning flash, chromatic aberration,
  damage vignette, grain.
- **HUD / telemetry**: screen FPS, AI video FPS, chunk ms, input→AI-frame delay, buffer depth,
  underruns/dropped, prompt state, warp toggle, input overlay.
- **Closed loop**: ring-plane crossing tests, ray-sphere fireball hits, HP/damage, win/lose,
  restart, storm trigger at ring 4 → prompt switch (patched engine) + shader storm.

## Known limitations / next checks

Depth-aware occlusion is live only in AI-dragon mode and updates once per chunk; the threshold
(`smoothstep(.40, .60)` on the normalized inverse depth) may need tuning for new prompts/seeds.
Set `STORM_DEPTH=0` to restore the previous draw-over-dragon behaviour. Live 5090 profiling
(`play_live.py --headless 130 --loop`) is recorded in the technical report. The default seed uses `examples/03` intrinsics (`fx≈415.5`), so the hard-coded
`camera.K_MODEL` (from `examples/05`, `fx≈502.9`) must be aligned with the chosen seed before
live recording.
