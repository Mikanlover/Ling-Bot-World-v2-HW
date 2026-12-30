"""Monocular depth for depth-aware neural/canvas compositing.

Runs a small Depth Anything V2 model on a generated AI frame and returns a normalized
inverse-depth map: 1.0 = near (dragon / rider hands), 0.0 = far (sky, distant landscape).

The renderer uploads this map and lets the background pass write it into the depth buffer, so
the 3D rings/orbs are naturally depth-tested behind the baked-in dragon without a hand-drawn
dragon mask. The map is computed from the current AI frame, so it follows the camera warp.

Optional dependency: torch + transformers + Pillow (all present in the engine's .venv).
Disable with STORM_DEPTH=0 or choose another HF model with STORM_DEPTH_MODEL=...
"""
import os
import time

import numpy as np

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


class DepthEstimator:
    def __init__(self, model_name=None, device=None):
        self.model_name = model_name or os.environ.get("STORM_DEPTH_MODEL", DEFAULT_MODEL)
        self.ok = False
        self.device = device
        self.processor = None
        self.model = None
        self.torch = None
        self._load()

    def _load(self):
        try:
            t0 = time.time()
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            from PIL import Image  # noqa: F401  (processor expects PIL images)

            self.torch = torch
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.processor = AutoImageProcessor.from_pretrained(self.model_name, use_fast=False)
            self.model = AutoModelForDepthEstimation.from_pretrained(self.model_name)
            self.model.to(self.device).eval()
            self.ok = True
            print(f"depth model {self.model_name} on {self.device} loaded in {time.time() - t0:.1f} s",
                  flush=True)
        except Exception as e:  # keep the game playable without the optional model
            print(f"depth model disabled ({type(e).__name__}: {e})", flush=True)
            self.ok = False

    def estimate(self, rgb):
        """rgb: uint8 HxWx3 -> float32 HxW normalized inverse depth (1 near, 0 far)."""
        if not self.ok:
            return None
        from PIL import Image
        h, w = rgb.shape[:2]
        torch = self.torch
        img = Image.fromarray(np.ascontiguousarray(rgb[..., :3], dtype=np.uint8), "RGB")
        with torch.inference_mode():
            inputs = self.processor(images=img, return_tensors="pt").to(self.device)
            out = self.model(**inputs).predicted_depth
            out = torch.nn.functional.interpolate(
                out.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
            d = out.detach().float().cpu().numpy()
        d = np.maximum(d, 0.0)
        hi = float(np.percentile(d, 99))
        dn = np.sqrt(np.clip(d / max(hi, 1e-4), 0.0, 1.0)).astype(np.float32)
        return dn


class AsyncDepth:
    """Background depth worker: never blocks the engine consumer thread.

    Only one request is kept pending (latest chunk wins). ``latest()`` returns the most recent
    finished map, so the renderer can use the previous chunk's foreground depth while the new
    one is being estimated; the dragon stays near the camera and the map is warped with the RGB
    frame, so a one-chunk lag does not misalign during camera motion.
    """
    def __init__(self, model_name=None):
        import threading
        self._lock = threading.Lock()
        self._req = None
        self._depth = None
        self._cond = threading.Condition(self._lock)
        self._stop = False
        self.est = DepthEstimator(model_name)
        self._thread = threading.Thread(target=self._run, name="depth-worker", daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            with self._cond:
                while self._req is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                rgb, chunk = self._req
                self._req = None
            try:
                d = self.est.estimate(rgb)
            except Exception as e:
                print(f"depth estimate failed: {type(e).__name__}: {e}", flush=True)
                d = None
            if d is not None:
                with self._lock:
                    self._depth = d

    def submit(self, rgb, chunk):
        if not self.est.ok:
            return
        # copy: the source may reuse its frame buffer while we estimate
        frame = np.ascontiguousarray(rgb).copy()
        with self._cond:
            self._req = (frame, chunk)
            self._cond.notify()

    def latest(self):
        with self._lock:
            return self._depth

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify()
