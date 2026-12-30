# AI Usage Log — Storm Rider (CSC4140 Computer Graphics, Final Project, AI Option)

This log records the AI assistance used for the Storm Rider project, as required by the
AI Option assignment policy (mandatory disclosure of coding assistants, asset generators and
runtime AI models).

## 1. AI coding assistants

- **DeepSeek Harness coding agent (DeepSeek-Flash model)** — used interactively by the student
  for:
  - implementing the `LingBotWorldPipeline` prompt-switch / composite-input patch and its
    pre-encoded prompt cache,
  - building the Storm Rider game loop pieces (6-DoF camera physics, pose planner, frame buffer,
    composite-input event queue, ring/orb rules, landing cutscene, renderer shaders and HUD),
  - writing and debugging CPU tests (camera, game rules, frame buffer, engine bridge),
  - drafting this report and report figures via `storm-rider/report/build_report.py`.
  - The assistant's suggestions were reviewed, integrated and tested by the student; all
    reported metrics are traceable to repository benchmarks or local CPU simulations.
- **No other AI coding assistants are recorded** for this repository. Teammate-authored
  commits in the git history (seed selection, dragon-foreground candidates, asset tooling)
  were reviewed manually by the team; no additional assistant, autocomplete or agent tool was
  used for them.

## 2. AI-generated assets

- **Dragon foreground candidates** (team-generated during project development):
  - `storm-rider/assets/dragon_src/candidate_magenta_flight.png` — prompt title
    "Dragon Rider's Flight Over Magenta-1"
  - `storm-rider/assets/dragon_src/candidate_emerald_wings.png` (selected as
    `assets/dragon_fg.png`) — prompt title "Dragon Rider Over Emerald Wings-2"
  - **Image generator/model used:** the exact generator/model and version were not recorded
    at generation time, and the PNG files carry no generator metadata. The candidates are
    team-generated images dated 2026-12-18; their prompts are fully documented below and in
    `assets/dragon_src/PROMPTS.md` (which lists suggested tools: ChatGPT / Gemini / Google
    Imagen / Firefly, Midjourney, or a local Stable Diffusion / Flux).
  - Prompt family: first-person POV from a dragon saddle, rider's leather-gloved hands on reins,
    emerald dragon neck/head and long bat-like wings in the lower frame, flat pure magenta
    chroma-key background (#FF00FF), 16:9. Full prompt and negative prompt are in
    `assets/dragon_src/PROMPTS.md`.
- **Seed photograph** `storm-rider/assets/seed/image.jpg`: Pexels photo by Andrea Ngo (not
  AI-generated; attribution and source URL in `storm-rider/assets/seed/CREDITS.md`).
- **AI-dragon composite seed** `storm-rider/assets/seed_dragon/image.jpg`: generated
  programmatically (PIL) by `storm-rider/tools/make_dragon_seed.py` by compositing our
  `dragon_fg.png` cutout over the lake seed; no generative image model used for this composite.
- **Prompt text for the dragon seed** (`assets/seed_dragon/prompt.txt`): adapted from the
  upstream repository's `examples/05/prompt.txt` dragon scene prompt, modified for Storm Rider's
  lake setting and for the composed seed.
- **Other game assets**: dragon alpha layers (`dragon_left.png`, `dragon_right.png`,
  `dragon_body.png`) and fonts (Cinzel, IBM Plex Mono, OFL licenses included) are from the
  team's earlier asset pipeline; no external generative AI was used for the procedural 3D
  meshes, spark sprites, or shaders.

## 3. Runtime AI models

- **World model (runtime):** `robbyant/lingbot-world-v2-1.3b-causal-fast` (1.3B causal-fast
  LingBot-World 2.0 DiT), with shared T5/VAE assets from the 14B causal-fast release. It is
  driven through the optimized single-GPU `lingbot` realtime engine (Pathway A).
- **Runtime prompt events** (authored by deterministic game rules, not an autonomous agent):
  - ring 4 -> `storm`: thunderstorm weather, same terrain and landscape features.
  - height >= 2.4 above the course rail during storm -> `thunder`: camera climbing into towering
    thunderclouds; same terrain, dragon and rider stay in place.
  - landing zone -> prompt sequence `landing` -> `landing_touch` -> `landed` for an AI-generated
    front-facing dragon-face descent, touchdown and rest.
  - Prompt suffixes are in `storm-rider/engine_feed.py` (`STORM_SUFFIX`, `THUNDER_SUFFIX`,
    `LANDING_SUFFIX`, `LANDING_TOUCH_SUFFIX`, `LANDED_SUFFIX`); all are T5-encoded once before
    the rollout so prompt switching never loads T5 inside the live loop.
- **No runtime LLM or VLM agent** is currently used in the game loop; all game state (rings,
  orbs, HP, landing, win/lose) is deterministic code. A future LLM Director/VLM referee is listed
  as future work only.

## 4. Major engineering bugs resolved

- **Prompt switching without restart:** added pre-encoded prompt contexts and re-initialised the
  cross-attention K/V cache at a chunk boundary (`init_crossattn_cache`) through
  `composite_input_provider`; added disk-cache fallback and one-time warnings for unencoded
  prompts.
- **Landing never appearing after merge:** the free-flight merge kept a 5 s landing grace that
  was too short for the pad distance and allowed the 120 s time limit to end the run during the
  cutscene. Fixed with distance-scaled grace (min-speed travel time + margin), skipping the
  time limit while landing is active or cinematic, and locking the camera position during the
  cutscene. Also fixed HUD/foreground suppression using both `cinematic` and `landed` states so
  the pre-landing view never returns at the end card; end card freezes the last AI frame and
  keeps `Press R to restart`.
- **Camera latency vs. warp blur vs. duplicate dragon:** warping the entire frame including the
  baked AI dragon blurred wings during mouse look; compositing an un-warped dragon patch/raw
  layer over the warped frame produced a second dragon that converged on mouse release, and a
  fixed cutout mask showed additional copies when the model redrew the dragon. Final design
  draws exactly one un-zoomed generated frame with residual rotation warp, bicubic
  Catmull-Rom sampling and a mild unsharp mask; the silhouette mask was removed (3D rings/orbs
  draw over the dragon by design). FrameBuffer prefill was reduced from 4 to 2 frames for
  latency.
- **Landing end scene drift:** entering the end state stopped renderer updates from accepting
  new AI frames, freezing the end-card scene.
- **Sprint, ring count and size:** added Shift throttle boost (up to 34 u/s), increased rings
  from 8 to 12 (need 7 passed) and ring radius to 6.0 (1.2x).
- **Game content drawing over the AI dragon:** added depth-aware compositing for AI-dragon
  mode: a Depth Anything V2 Small monocular inverse-depth map is estimated once per chunk on a
  background worker (`storm-rider/depth.py`), attached to the generated frames, warped with the
  same residual homography as the RGB background, and written into the GL depth buffer by the
  background pass so rings/orbs/sprites behind the dragon are depth-tested out (no hand-drawn
  dragon mask; `STORM_DEPTH=0` restores draw-over). Kept off the frame pipeline so input-to-frame
  delay stays ~1.27 s.
- **Testing/merge cleanup:** 24 CPU tests pass (camera, rules, buffer, engine bridge; verified
  with `python -m pytest storm-rider/tests`); removed a duplicate merged test function and
  added regressions for landing grace, time-limit immunity, and camera position lock.

## 5. Verification statement

All numbers in the technical report are labelled as either (a) engine baseline measurements
from the bundled realtime-engine documentation (0.98 s/chunk, 16.1 FPS, 26.4 GB peak VRAM), or
(b) measurements from this repository (10-seed autopilot simulation, `lag_study.py`, and the
live headless run). Hardware used for our live measurements: NVIDIA GeForce RTX 5090 D
(32,607 MiB), AMD Ryzen 9 9950X3D (16 cores / 32 threads), 59 GiB RAM, Linux 7.0.0-56-generic,
NVIDIA driver 595.112.13 / CUDA 13.2, Python 3.12.16, PyTorch 2.8.0+cu128 (CUDA 12.8). Live Storm Rider profiling fields in Table 3 of the report are
filled from the measured RTX 5090 headless run; no placeholder values were fabricated.
