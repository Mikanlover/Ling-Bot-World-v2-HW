"""Bridge between the real LingBot-World engine and the game.

The engine's `LiveSource` emits RGB frames chunk by chunk (16 frames per chunk, 13 in the
first chunk of a rollout) and calls `pipe.pose_provider(chunk_id, n_latents)` once per chunk.
This module replaces that provider with the game's own `PosePlanner`, so the world is rendered
for where the rider will be when the frames are actually shown, and labels every emitted frame
with the camera rotation it was generated for. The renderer's homography warp then turns that
rotation into the live camera rotation.

Nothing here imports torch or the engine until `build_live_source()` is called, so the module
and its tests run on the laptop.
"""
import os
import sys
import threading
import time
import math
from collections import deque

import numpy as np

from camera import ZERO_CTRL, rotation
from feed import AIFrame, LATENTS, PosePlanner, normalize_event


class _Control:
    """Minimal stand-in for InputState accepted by LiveSource when make_pose_provider is patched."""

    def __init__(self):
        self.slots = LATENTS
        self.playback_rate = 1.0
        self.chunk_offset = 0
        self.consumed = []


class EngineFeed:
    def __init__(self, buffer, sample_input, frame_num=1201, chunk_size=LATENTS, predict=True):
        self.buffer, self.sample_input = buffer, sample_input
        self.planner = PosePlanner(predict)
        self.frame_num, self.chunk_size = frame_num, chunk_size
        self.source = None
        self.prompt = "calm"
        self.prompts = {}
        self.prompt_switch_available = False
        self.ai_dragon = False           # live mode seeded with our dragon composite: no 2D overlay
        self._prompt_name = "calm"
        self._pending = deque()          # (prompt_name, steer, chunks), applied at the next chunk
        self._sequence = deque()         # scripted prompt sequence, one stage per chunk
        self._camera_steer = None
        self._camera_chunks = 0
        self.chunk_ms = 0.0
        self.alive = False
        self.plans = {}
        self._next_gid = 0
        self._reset = False
        self._wait_reset = False
        self._seen_first = False
        self._lock = threading.Lock()
        self._thread = None
        self._control = _Control()
        self.warmup_dropped = 0
        self.frames_seen = 0

    @property
    def control(self):
        return self._control

    def attach(self, source):
        self.source = source
        self._control.chunk_offset = getattr(source, "_chunk_base", 0)
        return self

    # --- game thread: queue composite inputs for the next chunk ---------------------------
    def apply_input(self, event):
        """Queue one runtime input event (prompt and/or camera action); applied atomically per chunk."""
        prompt, steer, chunks = normalize_event(event)
        sequence = None
        if isinstance(event, dict) and event.get("prompt_sequence"):
            sequence = [name for name in event["prompt_sequence"] if isinstance(name, str)]
            if sequence:
                prompt = None            # the prompt sequence drives the prompt instead
        if prompt is not None and not self.prompt_switch_available:
            prompt = None
        if sequence and not self.prompt_switch_available:
            sequence = None
        if prompt is None and steer is None and not sequence:
            return
        with self._lock:
            if sequence:
                self._sequence.extend(sequence)
            if prompt is not None or steer is not None:
                self._pending.append((prompt, steer, chunks))

    submit_composite = apply_input

    def _drain_inputs(self):
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
            next_sequence = self._sequence.popleft() if self._sequence else None
        for prompt, steer, chunks in pending:
            if prompt is not None and prompt in self.prompts:
                self._prompt_name = prompt
                self.prompt = prompt
            if steer is not None:
                # accepted on the wire as a steer pair or a full 6-DoF ctrl; padded/truncated to ctrl
                self._camera_steer = (tuple(steer) + ZERO_CTRL)[:len(ZERO_CTRL)]
                self._camera_chunks = max(1, int(chunks))
        if next_sequence is not None and self.prompt_switch_available and next_sequence in self.prompts:
            self._prompt_name = next_sequence
            self.prompt = next_sequence

    # --- called by the engine, on the generation thread, at each chunk start -------------
    def _prepare_chunk(self, chunk_id, n_latents):
        if self._reset and chunk_id > 0:
            self._reset = False
            self._wait_reset = True
            self.planner = PosePlanner(self.planner.predict)
            from lingbot.play.control import RolloutReset  # engine package, present on the 5090
            raise RolloutReset()
        if chunk_id == 0:
            if self._seen_first:
                self.planner = PosePlanner(self.planner.predict)
            self._seen_first = True
            self._reset = False
        self._drain_inputs()
        cam, ctrl = self.sample_input()
        if self._camera_chunks > 0 and self._camera_steer is not None:
            ctrl = self._camera_steer
            self._camera_chunks -= 1
        t0 = time.monotonic()
        plan = self.planner.plan(cam, ctrl, self.buffer.lateness)
        poses = self.planner.model_poses(plan)
        if chunk_id == 0:                       # first latent of a rollout is the seed anchor
            poses = poses.copy()
            poses[0] = np.eye(4, dtype=np.float32)
        frames = self.planner.frames(plan, t0)
        if chunk_id == 0:                       # 1 + 4 + 4 + 4 frames in a rollout's first chunk
            anchor = (rotation(*plan[0][0]), frames[0][0][1])
            flat = [anchor] + [item for latent in frames[1:] for item in latent]
        else:
            flat = [item for latent in frames for item in latent]
        gid = self._next_gid
        self._next_gid += 1
        with self._lock:
            self.plans[gid] = (flat, t0, int(chunk_id))
            for k in [k for k in self.plans if k < gid - 6]:
                del self.plans[k]
        prompt_text = self.prompts.get(self._prompt_name) if self.prompt_switch_available else None
        return np.ascontiguousarray(poses, dtype=np.float32), prompt_text

    def pose_provider(self, chunk_id, n_latents):
        poses, _ = self._prepare_chunk(chunk_id, n_latents)
        return poses

    def composite_provider(self, chunk_id, n_latents):
        """Pipeline hook: sample prompt and camera poses together so they apply to the same chunk."""
        poses, prompt_text = self._prepare_chunk(chunk_id, n_latents)
        out = {"kind": "composite_input", "input_types": ["camera_poses"], "poses": poses}
        if prompt_text is not None:
            out["input_types"].insert(0, "prompt")
            out["prompt"] = prompt_text
        return out

    # --- consumer thread: engine frames -> game buffer ------------------------------------
    def start(self):
        if self.source is None:
            raise RuntimeError("engine source not attached")
        self.alive = True
        self._thread = threading.Thread(target=self._run, name="engine-feed", daemon=True)
        self._thread.start()

    def _run(self):
        try:
            depth_worker, depth_chunk, depth_map = None, None, None
            depth_off = os.environ.get("STORM_DEPTH", "1") == "0"
            if self.ai_dragon and not depth_off:
                # Load the depth model while the engine warms up/compiles, then estimate each
                # chunk's depth on a background worker so no live frame ever waits for it.
                from depth import AsyncDepth
                depth_worker = AsyncDepth()
            for f in self.source.frames():
                if not self.alive:
                    break
                ready = getattr(self.source, "ready", None)
                if ready is not None and not ready.is_set():
                    self.warmup_dropped += 1
                    continue
                with self._lock:
                    rec = self.plans.get(f.chunk)
                if rec is None:
                    continue
                flat, t0, local_chunk = rec
                if self._wait_reset:
                    if local_chunk != 0:
                        continue
                    self._wait_reset = False
                # Depth-aware compositing in AI-dragon mode: one depth map per chunk, from the
                # first frame of the chunk, reused for its 16 frames (the renderer warps both RGB
                # and depth with the same homography, so it tracks camera motion).
                if depth_worker is not None:
                    if f.chunk != depth_chunk:
                        depth_worker.submit(f.rgb, f.chunk)
                        depth_chunk = f.chunk
                    latest = depth_worker.latest()
                    if latest is not None:
                        depth_map = latest
                R, t_target = flat[min(int(f.idx), len(flat) - 1)]
                self.buffer.push(AIFrame(rgb=f.rgb, R=R, t_input=t0, t_target=t_target,
                                         depth=depth_map if self.ai_dragon else None))
                self.frames_seen += 1
                rows = getattr(self.source, "timing_rows", None)
                if rows:
                    spc = rows[-1].get("s_per_chunk")
                    if spc and spc == spc:
                        self.chunk_ms = spc * 1000.0
        finally:
            self.alive = False

    def set_prompt(self, name):
        self.apply_input({"prompt": name})

    def prompt_provider(self, chunk_id):
        """Called by a prompt-only patched engine at each chunk start."""
        if not self.prompt_switch_available:
            return None
        return self.prompts.get(self._prompt_name)

    def restart(self):
        self.buffer.clear()
        self.planner = PosePlanner(self.planner.predict)
        self._reset = True
        self._wait_reset = True
        self._prompt_name = "calm"
        self.prompt = "calm"
        with self._lock:
            self._pending.clear()
            self._sequence.clear()
        self._camera_steer = None
        self._camera_chunks = 0

    def stop(self, timeout=10.0):
        self.alive = False
        if self.source is not None:
            try:
                self.source.close(timeout=timeout)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=timeout)


STORM_SUFFIX = ("Keep the exact same composition, horizon and landscape features; only the weather changes into a "
                "violent thunderstorm: dark towering storm clouds overhead, heavy rain shafts, lightning flashes over "
                "the mountains, dim cold light. The same terrain, mountains, forest and water stay in the same places; "
                "do not move or replace the landscape.")
THUNDER_SUFFIX = ("Keep the exact same composition, horizon and landscape features; the storm intensifies as the camera "
                  "climbs higher into towering thunderclouds: a dense dark cloud ceiling overhead, cracks of thunder and "
                  "branching lightning, heavy rain slanting past the lens, cold blue-grey light. The same terrain, "
                  "mountains, forest and water stay in the same places; do not move or replace the landscape.")
LANDING_SUFFIX = ("Keep the same alpine lake, mountains, forest and shoreline in the same places; now switch to a cinematic "
                  "front-facing shot of a huge emerald-green dragon's horned face as it descends toward a small lakeside "
                  "clearing to land: the dragon's face and folding leathery wings fill the foreground, the camera glides "
                  "smoothly down while the ground rises toward it, storm clouds tear open into warm golden light. The "
                  "landscape features stay in the same places; do not replace them.")
LANDING_TOUCH_SUFFIX = ("Keep the same landscape features; a close front view of the emerald-green dragon's face as it "
                        "flares its wings, reaches out its claws and touches down softly in the lakeside clearing: wet "
                        "scales, a gentle splash and ripples, warm golden light, the dragon's horned face stays centered "
                        "and looks toward the camera. The terrain, mountains, forest and water stay in the same places.")
LANDED_SUFFIX = ("Keep the same landscape features; the emerald-green dragon has landed and rests on the shore, its "
                 "horned face lowered toward the camera, wings folded, breathing calmly. The storm has cleared into "
                 "peaceful warm light, the water is still, and the journey comes to a gentle end. The terrain, "
                 "mountains, forest and water stay in the same places.")


def prompt_library(base_prompt, ai_dragon=False):
    """Named runtime prompts: calm, storm, ascending thunder, and the AI landing sequence stages."""
    keep_dragon = (" The same emerald-green dragon and its rider stay fixed at the center of the frame in the "
                   "same place." if ai_dragon else "")
    return {
        "calm": base_prompt,
        "storm": base_prompt + " " + STORM_SUFFIX + keep_dragon,
        "thunder": base_prompt + " " + THUNDER_SUFFIX + keep_dragon,
        "landing": base_prompt + " " + LANDING_SUFFIX,
        "landing_touch": base_prompt + " " + LANDING_TOUCH_SUFFIX,
        "landed": base_prompt + " " + LANDED_SUFFIX,
    }


HERE = os.path.dirname(os.path.abspath(__file__))
SEED_DIR = os.path.join(HERE, "assets", "seed")
DRAGON_SEED_DIR = os.path.join(HERE, "assets", "seed_dragon")


def output_size(img_w, img_h, max_area=480 * 832, vae_stride=8, patch=2):
    """Model output size for an input image and max_area (same formula as lingbot.play.live)."""
    ar = img_h / img_w
    lat_h = round(math.sqrt(max_area * ar) // vae_stride // patch * patch)
    lat_w = round(math.sqrt(max_area / ar) // vae_stride // patch * patch)
    return lat_w * vae_stride, lat_h * vae_stride


def resolve_paths(engine_root, scene="lake", image=None, action_path=None):
    """Resolve the seed image path, action_path (intrinsics dir) and scene dir for a named example scene."""
    engine_root = os.path.abspath(engine_root)
    if engine_root not in sys.path:
        sys.path.insert(0, engine_root)
    from lingbot.cli import SCENES
    scene_dir = os.path.join(engine_root, SCENES[scene])
    return (image or os.path.join(scene_dir, "image.jpg"), action_path or scene_dir, scene_dir)


def resolve_inputs(engine_root, seed_dir=None, scene="lake", image=None, action_path=None, prompt=None):
    """Use our project seed directory when present, otherwise fall back to an engine example scene."""
    if seed_dir and os.path.isdir(seed_dir):
        image = image or os.path.join(seed_dir, "image.jpg")
        action_path = action_path or seed_dir
        if prompt is None:
            p = os.path.join(seed_dir, "prompt.txt")
            if os.path.isfile(p):
                prompt = open(p).read().strip()
        if os.path.isfile(os.path.join(action_path, "intrinsics.npy")):
            return image, action_path, prompt, seed_dir
    image, action_path, scene_dir = resolve_paths(engine_root, scene, image, action_path)
    if prompt is None:
        prompt = open(os.path.join(scene_dir, "prompt.txt")).read().strip()
    return image, action_path, prompt, scene_dir


def build_live_source(engine_root, engine_feed, scene="lake", seed_dir=None, image=None, action_path=None,
                      prompt=None, storm_prompt=None, frame_num=1201, chunk_size=LATENTS, seed=42,
                      ckpt_dir=None, assets_dir=None, decoder_gpu=None, loop=True,
                      timing_tsv=None, ai_dragon=None, max_area=480 * 832, timesteps_index=None):
    """Build the engine's real GPU pipeline + LiveSource with EngineFeed's pose provider.

    Call this on the 5090 PC, inside a process using the engine's `.venv`.
    """
    engine_root = os.path.abspath(engine_root)
    if engine_root not in sys.path:
        sys.path.insert(0, engine_root)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(engine_root, ".inductor_cache"))
    os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    from PIL import Image
    import lingbot.play.control as control_mod
    import lingbot.play.live as live

    image, action_path, prompt, _ = resolve_inputs(engine_root, seed_dir, scene, image, action_path, prompt)
    if ai_dragon is None:
        ai_dragon = bool(seed_dir) and os.path.abspath(seed_dir) == os.path.abspath(DRAGON_SEED_DIR)
    engine_feed.ai_dragon = bool(ai_dragon)
    ckpt_dir = ckpt_dir or os.path.join(engine_root, "weights", "lingbot-world-v2-1.3b-causal-fast")
    assets_dir = assets_dir or os.path.join(engine_root, "weights", "lingbot-world-v2-14b-causal-fast")
    print(f"building engine pipeline from {engine_root} (first start compiles ~2.5 min)...", flush=True)
    img = Image.open(image).convert("RGB")
    width, height = live.output_size(*img.size, max_area=max_area)
    print(f"model output {width}x{height} (max_area={max_area}, timesteps={timesteps_index})", flush=True)
    pipe = live.build_pipe(ckpt_dir, assets_dir, preset="fast", decoder_device_id=decoder_gpu)
    if getattr(pipe, "SUPPORTS_PROMPT_PROVIDER", False):
        library = prompt_library(prompt, ai_dragon=engine_feed.ai_dragon)
        if storm_prompt:
            library["storm"] = storm_prompt
        engine_feed.prompts = library
        engine_feed.prompt_switch_available = True
        pipe.preencode_prompts = [text for name, text in library.items() if name != "calm"]
        pipe.prompt_provider = engine_feed.prompt_provider
        if getattr(pipe, "SUPPORTS_COMPOSITE_INPUT", False):
            pipe.composite_input_provider = engine_feed.composite_provider
    orig = control_mod.make_pose_provider
    control_mod.make_pose_provider = lambda state, planner=None, walltime=None: engine_feed.pose_provider
    try:
        src = live.LiveSource(pipe, img, action_path, prompt, frame_num=frame_num, chunk_size=chunk_size,
                              seed=seed, timing_tsv=timing_tsv, width=width, height=height,
                              loop=loop, control=engine_feed.control, max_area=max_area,
                              timesteps_index=timesteps_index)
    finally:
        control_mod.make_pose_provider = orig
    engine_feed.attach(src)
    return src, prompt
