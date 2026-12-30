# Storm Rider — User Guide

**CSC4140 Computer Graphics — Final Project (AI Option)**

**Authors:** Wang SiYuan (122020184), NOUVEAU Remi (326040016), Li Jiachen (326040013)

Storm Rider is a closed-loop dragon-riding game built on the
**LingBot-World 2.0 (1.3B causal-fast)** real-time world model. The model generates the live
landscape and dragon stream; the game draws 3D rings, orbs, projectiles, weather effects,
light sprites and the HUD at 60 FPS on top of it, with depth-aware occlusion so game objects
pass behind the generated dragon without a hand-authored dragon mask.

This `final/` folder is the submission copy. It contains a runnable source tree; model weights
and virtual environments are intentionally **not** copied here because they are large
(do not submit multi-GB weights).

## Folder contents

| Path | What it is |
|---|---|
| `storm-rider/` | Complete game project: source, assets, tests, tools, report source and figures |
| `lingbot/`, `reference/` | Patched LingBot-World 2.0 real-time engine source (Pathway A) |
| `examples/`, `tools/`, `bench/`, `patches/` | Engine examples, profiling tools and engine patch |
| `Storm_Rider_Report.pdf` | 5-page technical report (copy also in `storm-rider/report/`) |
| `AI_Usage_Log.md` | AI assistance disclosure log (copy also in `storm-rider/`) |
| `requirements.txt`, `setup.sh`, `pyproject.toml` | Engine environment / weight download setup |
| `storm-rider/requirements.txt` | CPU-local game requirements (moderngl, pygame-ce, numpy) |

For deeper implementation details see `storm-rider/README.md` and the technical report.

## Requirements

- **Local no-GPU mode:** Python 3.10+, `moderngl`, `pygame-ce`, `numpy` (see
  `storm-rider/requirements.txt`).
- **Live mode:** Linux with an NVIDIA GPU (measured on **RTX 5090 D 32 GB**, sm_120),
  Python 3.12, PyTorch 2.8.0+cu128, CUDA-capable driver, plus the
  LingBot-World 2.0 1.3B causal-fast weights and shared T5/VAE assets.
- **Depth-aware occlusion (live AI-dragon mode):** `torch`, `transformers`, `Pillow` and the
  public Hugging Face model `depth-anything/Depth-Anything-V2-Small-hf` (auto-downloaded once;
  already present in the engine virtual environment). Disable with `STORM_DEPTH=0`.

## Where to put the AI models (ignored by Git)

Model weights are large and are **ignored by Git** (`weights/`, `models/`, `*.safetensors`,
`*.pth`, `*.ckpt` and HF caches are in `.gitignore`). Never commit them or a Hugging Face token.

The engine expects this layout (default paths relative to the `final/` folder):

```text
final/weights/
├── lingbot-world-v2-1.3b-causal-fast/     # 1.3B DiT: model-*.safetensors, index, assets/
└── lingbot-world-v2-14b-causal-fast/      # shared assets: Wan2.1_VAE.pth,
                                           # models_t5_umt5-xxl-enc-bf16.pth, config.json,
                                           # google/umt5-xxl/{tokenizer*, spiece.model, ...}
```

Three ways to provide them:

1. **Reuse the parent repo weights (this machine)** — no copy needed; pass the flags shown in
   the live section below:
   `--ckpt-dir ../weights/lingbot-world-v2-1.3b-causal-fast`
   `--assets-dir ../weights/lingbot-world-v2-14b-causal-fast`.
2. **Copy or move weights into `final/weights/`** — then the default paths work and you can
   omit `--ckpt-dir` / `--assets-dir`:
   ```bash
   mkdir -p weights
   cp -a ../weights/lingbot-world-v2-1.3b-causal-fast weights/
   cp -a ../weights/lingbot-world-v2-14b-causal-fast weights/
   ```
3. **Download fresh with `setup.sh`** from inside `final/` (requires network and a HF token
   with access to the gated `robbyant` weights; the token is read from the environment and is
   never stored in the repo):
   ```bash
   HF_TOKEN=hf_your_token ./setup.sh
   # or: export HF_TOKEN=hf_your_token && ./setup.sh
   ```
   The same download commands `setup.sh` runs are plain `hf download
   robbyant/lingbot-world-v2-1.3b-causal-fast --local-dir weights/lingbot-world-v2-1.3b-causal-fast`
   and the shared T5/VAE files into `weights/lingbot-world-v2-14b-causal-fast`.

**Optional depth-estimation model** (Depth Anything V2 Small, used for depth-aware dragon
occlusion): by default it is fetched on first live run into the Hugging Face cache
(`~/.cache/huggingface/`), not into this repo. To keep it in the ignored weights folder
instead, download e.g.
`hf download depth-anything/Depth-Anything-V2-Small-hf --local-dir weights/depth-anything/Depth-Anything-V2-Small-hf`
and run with `STORM_DEPTH_MODEL=$PWD/weights/depth-anything/Depth-Anything-V2-Small-hf`.
Set `STORM_DEPTH=0` to disable depth occlusion entirely.

## Quick start — local CPU mode (no GPU, no weights)

Run from this `final/` folder using the engine virtual environment in the parent repository:

```bash
cd /home/imaginec/CSC4140/lingbot-world-v2-realtime/final
../.venv/bin/python storm-rider/main.py
```

No-window autopilot demo with screenshots:

```bash
../.venv/bin/python storm-rider/main.py --demo shots --seconds 20 --shots 5,10,15
```

Run the CPU test suite (24 tests):

```bash
../.venv/bin/python -m pytest storm-rider/tests
```

## Quick start — live mode on the RTX 5090

The weights and inductor cache live in the parent repository in this workspace; point to them
with the flags below:

```bash
cd /home/imaginec/CSC4140/lingbot-world-v2-realtime/final

TORCHINDUCTOR_CACHE_DIR=../.inductor_cache \
../.venv/bin/python storm-rider/play_live.py \
  --ckpt-dir ../weights/lingbot-world-v2-1.3b-causal-fast \
  --assets-dir ../weights/lingbot-world-v2-14b-causal-fast
```

Headless autopilot / stability & profiling run:

```bash
TORCHINDUCTOR_CACHE_DIR=../.inductor_cache \
../.venv/bin/python storm-rider/play_live.py --headless 130 --loop \
  --timing-tsv /tmp/storm_live.tsv \
  --ckpt-dir ../weights/lingbot-world-v2-1.3b-causal-fast \
  --assets-dir ../weights/lingbot-world-v2-14b-causal-fast
```

If `final/` is moved to another machine, either create `final/.venv` and `final/weights` by
running `HF_TOKEN=hf_... ./setup.sh` from this folder, or pass `--engine-root`, `--ckpt-dir`
and `--assets-dir` pointing to your installation. First launch compiles kernels (~1.5–2 min);
later starts are faster using the cached `.inductor_cache`.

Optional live speed/quality controls:

```bash
# fewer background pixels (default 1.0 -> 832x464)
 ../.venv/bin/python storm-rider/play_live.py --render-scale 0.6
# fewer denoising passes per chunk (default 4 = distilled schedule)
 ../.venv/bin/python storm-rider/play_live.py --denoise-steps 2
# disable depth-aware occlusion (old draw-over-dragon behaviour)
 STORM_DEPTH=0 ../.venv/bin/python storm-rider/play_live.py
```

## Controls

| Input | Action |
|---|---|
| `W` / `S` | Speed up / slow down |
| `Shift` | Sprint (full throttle; `W+Shift` max sprint) |
| `A` / `D` | Side-slip left / right |
| `Q` / `E` | Bank left / right |
| Mouse | Look / steer yaw and pitch (relative pointer) |
| `Space` | Fire at orbs |
| `R` | Restart run (soft reset of the world) |
| `F1` | Toggle telemetry HUD |
| `F2` | Toggle latency-hiding homography warp |
| `Esc` | Quit |

## How to play

- Fly the dragon through **at least 7 of 12 rings**; missed rings and hostile orbs cost HP.
- After **ring 4** the storm breaks (runtime prompt switch `storm`).
- During the storm, climb high above the course (height ≥ 2.4) to trigger `thunder`.
- After the last ring with enough rings passed, a glowing **landing zone** appears beside the
  course. Descend into it to start the AI-directed landing cutscene
  (`landing` → `landing_touch` → `landed`). Missing the zone loses the run.
- The run lasts up to 120 s outside the landing cutscene.

## What is implemented (CG integration)

- **SE(3) camera kinematics / pinhole projection:** OpenCV-convention camera-to-world poses,
  full yaw/pitch/roll, six-DoF dragon flight and per-latent relative poses fed to the model.
- **Asynchronous producer–consumer ring buffer:** engine generation thread → pinned frame
  queue → `FrameBuffer` pacer → 60 Hz render loop, with underrun/drop/latency telemetry.
- **Latency masking:** pose planner predicts the view at display time; residual rotation
  homography `H = K_now R_frameᵀ R_now K_frame⁻¹` warps the AI frame, with Catmull-Rom bicubic
  sampling and edge smearing.
- **Depth-aware compositing:** a monocular Depth Anything V2 Small inverse-depth map
  (`storm-rider/depth.py`) is estimated once per chunk on a background worker, warped with the
  same homography as RGB, and written into the GL depth buffer by the background pass; rings,
  orbs and sprites behind the generated dragon are depth-tested out.
- **Hybrid 3D rasterization:** ModernGL torus rings, spheres, additive billboard sprites,
  sky/ground ambient lighting and landing-zone glow.
- **GLSL post-processing:** storm desaturation, procedural rain, lightning flash, chromatic
  aberration, damage vignette, film grain and unsharp mask.
- **Closed-loop rules and prompt events:** ring/orb geometry, HP, win/lose, restart, and
  pre-encoded mid-session prompt/composite-input switches (`storm`, `thunder`, `landing`,
  `landing_touch`, `landed`) without restarting the world.

## Deliverables in this folder

- **Source repository:** `storm-rider/` + patched `lingbot/` engine + setup/requirements files.
- **Technical report:** `Storm_Rider_Report.pdf` (5 pages, SIGGRAPH-style, measured RTX 5090
  profiling in Table 3 and hardware test platform in Section 4.3).
- **AI disclosure log:** `AI_Usage_Log.md`.
- **Gameplay video (2–3 minute raw 1.0× MP4 with HUD):** not included in the current folder;
  add the recording before final submission if required by the course checklist.

## Documentation map

- `storm-rider/README.md` — full project details, runtime hooks, camera/controls and design notes.
- `storm-rider/report/Storm_Rider_Report.pdf` — technical report (same PDF as top level).
- `storm-rider/AI_Usage_Log.md` — AI log copy.
- `storm-rider/report/README.md` — how to rebuild the report PDF and figures.
- `AI_Usage_Log.md` — root-level AI log copy.
