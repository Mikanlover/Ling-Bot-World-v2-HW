"""Where AI frames come from, and the buffer between that and the screen.

Every frame carries the camera rotation it was generated for, so the renderer can warp it to the
camera of right now. FakeFeed stands in for the model: a painted sky with the engine's timing.
"""
import collections
import math
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
import pygame

from camera import H, K_MODEL, W, rotation

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")

FPS = 16
LATENTS, STRIDE = 4, 4                 # a chunk is 4 latents of 4 frames
LATENT_S = STRIDE / FPS
# engine README: 0.98 s per chunk = 0.64 s transformer + 0.34 s decoder, frames leaving per latent
DIT_S, DECODE_S = 0.64, 0.34


@dataclass
class AIFrame:
    rgb: np.ndarray
    R: np.ndarray                      # camera-to-world rotation it was generated for
    t_input: float                     # when the input behind it was sampled
    t_target: float = None             # when the planner expected it to be on screen
    depth: object = None               # optional monocular inverse-depth map (1 near, 0 far)


def normalize_event(event):
    """Normalize a game/runtime event into ``(prompt_name, steer, chunks)``.

    Accepted forms (the composite form mirrors the realtime server's ``composite_input``):

        "prompt:storm"
        {"prompt": "thunder"}
        {"input_types": ["prompt", "camera_actions"], "prompt": "thunder",
         "camera_actions": {"steer": [1.0, 0.0, 0.0, 0.0, 0.5], "chunks": 2}}
        {"prompt": "thunder", "steer": [1.0, 0.0, 0.0, 0.0, 0.5], "chunks": 1}

    ``steer`` is a one-chunk camera action override shared with the prompt as one atomic input
    for the next generated chunk: the 6-DoF control vector (throttle, strafe, roll, yaw_rate,
    pitch_rate); a legacy 2-element pair is passed through as-is. Missing parts come back as
    ``None``.
    """
    if isinstance(event, str):
        prompt = event[7:].strip() if event.startswith("prompt:") else None
        return prompt or None, None, 1
    if not isinstance(event, dict):
        return None, None, 1
    prompt = event.get("prompt")
    if isinstance(prompt, str) and prompt.startswith("prompt:"):
        prompt = prompt[7:]
    prompt = prompt or None
    action = event.get("camera_actions")
    if action is None and ("steer" in event or "camera_steer" in event):
        action = {"steer": event.get("steer", event.get("camera_steer")), "chunks": event.get("chunks", 1)}
    steer, chunks = None, 1
    if isinstance(action, dict):
        s = action.get("steer")
        if s is None and "x" in action and "y" in action:
            s = [action["x"], action["y"]]
        if isinstance(s, (list, tuple)) and len(s) >= 2 and all(isinstance(v, (int, float)) for v in s):
            steer = tuple(float(v) for v in s)
            chunks = max(1, int(action.get("chunks", 1)))
    elif isinstance(action, (list, tuple)) and len(action) >= 2 and \
            all(isinstance(v, (int, float)) for v in action):
        steer = tuple(float(v) for v in action)
    return prompt, steer, chunks


class FrameBuffer:
    """Producer: model thread, in bursts. Consumer: 60 Hz render loop, taking frames at a steady 16 FPS.

    The model is slightly faster than 16 FPS, so frames (and delay) would pile up for ever. The depth
    goes up and down with every chunk; only its recent minimum is real slack, so playback runs up to
    10 % fast while that minimum is above SPARE, and up to 10 % slow below it rather than running dry."""
    SPARE, WINDOW = 2, 1.2

    def __init__(self, prefill=4, maxlen=48):
        self.q, self.lock = collections.deque(), threading.Lock()
        self.prefill, self.maxlen = prefill, maxlen
        self.current, self.next_due = None, None
        self.underruns = self.dropped = self.shown = 0
        self.ages = collections.deque(maxlen=200)
        self.times = collections.deque(maxlen=33)  # when recent frames went up, for the measured FPS
        self.depths = collections.deque()      # (time, depth) over the last WINDOW seconds
        self.lateness = 0.0                    # smoothed: shown minus planned time, read by the planner

    def push(self, frame):
        with self.lock:
            if len(self.q) >= self.maxlen:
                self.q.popleft()
                self.dropped += 1
            self.q.append(frame)

    def clear(self):
        with self.lock:
            self.q.clear()
            self.depths.clear()
            self.current = self.next_due = None

    def fps(self):
        return (len(self.times) - 1) / (self.times[-1] - self.times[0]) if len(self.times) > 1 and self.times[-1] > self.times[0] else 0.0

    def depth(self):
        return len(self.q)

    def poll(self, now):
        """The frame to show now. Never blocks: if the model is late, the last frame stays up."""
        with self.lock:
            if self.next_due is None:
                if len(self.q) < self.prefill:
                    return self.current
                self.next_due = now
            while now >= self.next_due:
                if not self.q:
                    self.underruns += 1
                    self.next_due = None       # refill before resuming, instead of stuttering
                    break
                self.current = self.q.popleft()
                self.shown += 1
                self.times.append(now)
                self.ages.append(now - self.current.t_input)
                if self.current.t_target is not None:
                    self.lateness += .05 * (now - self.current.t_target - self.lateness)
                self.depths.append((now, len(self.q)))
                while self.depths[0][0] < now - self.WINDOW:
                    self.depths.popleft()
                slack = min(d for _, d in self.depths) - self.SPARE
                self.next_due += (1 / FPS) / (1 + max(-.1, min(.1, .05 * slack)))
            return self.current


class PosePlanner:
    """Once per chunk: decides which camera orientations the model should draw next.

    Frames are seen about `lead` seconds after the input is sampled, so with predict=True we ask for
    the view the player will have by then. `lead` is learned from how late frames really are.
    Steps are capped at the engine's 45 deg/s."""
    MAX_STEP = math.radians(45) * LATENT_S

    def __init__(self, predict=True):
        self.predict, self.lead = predict, DIT_S + 4 / FPS
        self.yaw = self.pitch = self.roll = 0.0
        self.pos = None

    def plan(self, cam, ctrl, lateness=0.0):
        self.lead = max(.3, min(2.5, self.lead + .3 * lateness))
        out = []
        for i in range(LATENTS):
            ahead = self.lead + (i + 1) * LATENT_S if self.predict else 0.0
            c = cam.predicted(ahead, ctrl)
            if not self.predict:                      # spread the catch-up over the chunk
                f = 1 / (LATENTS - i)
                t = tuple(a + (b - a) * f for a, b in zip((self.yaw, self.pitch, self.roll),
                                                         (c.yaw, c.pitch, c.roll)))
            else:
                t = c.yaw, c.pitch, c.roll
            start = (self.yaw, self.pitch, self.roll)
            self.yaw, self.pitch, self.roll = (a + max(-self.MAX_STEP, min(self.MAX_STEP, b - a))
                                               for a, b in zip(start, t))
            move = np.zeros(3) if self.pos is None else rotation(*start).T @ (c.pos - self.pos)
            # Keep the model's camera on the forward track: large lateral/vertical translations make it
            # dive toward the water/forest (and our rotation warp ignores translation anyway).
            if self.pos is not None:
                move = np.array([move[0] * .15, move[1] * .15, move[2]], dtype=float)
            self.pos = np.array(c.pos, dtype=float)
            out.append((start, (self.yaw, self.pitch, self.roll), move))
        return out

    def frames(self, plan, t0):
        """Per latent: [(rotation, time it should be on screen)] for its 4 frames."""
        return [[(R, t0 + self.lead + (i + (j + 1) / STRIDE) * LATENT_S)
                 for j, R in enumerate(self.frame_rotations(seg))] for i, seg in enumerate(plan)]

    @staticmethod
    def frame_rotations(segment):
        a, b, _ = segment
        return [rotation(*(x + (y - x) * f for x, y in zip(a, b))) for f in (0.25, 0.5, 0.75, 1.0)]

    @staticmethod
    def model_poses(plan, scale=0.5 / (12.0 * LATENT_S)):
        """Frame-to-frame relative SE(3) poses [4,4,4], the format of the engine's pose_provider.

        The model has no real units: 1.0 is its fastest motion, so cruising is mapped to 0.5."""
        out = []
        for a, b, move in plan:
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = rotation(*a).T @ rotation(*b)
            T[:3, 3] = move * scale / max(1.0, np.linalg.norm(move) * scale)
            out.append(T)
        return np.stack(out)


class FakeFeed:
    """Paints a photographic landscape for any camera rotation, at the real engine's pace.

    Uses examples/03 (the lake) as a still world plate, mirror-padded on all sides so rotation never
    runs off the image. It is only a stand-in for the neural stream: same resolution, same timing,
    same pose/camera contract."""

    def __init__(self, buffer, sample_input, predict=True):
        self.buffer, self.sample_input = buffer, sample_input      # sample_input() -> (camera, ctrl)
        self.planner = PosePlanner(predict)
        self.storm = 0.0
        self.prompt = "calm"
        self._sequence = collections.deque()
        self.chunk_ms = 0.0
        self.alive, self.session = True, 0
        self.plate = self._load_plate()
        self.pano = None if self.plate is not None else self._panorama()
        if self.plate is not None:
            ph, pw = self.plate.shape[:2]
            self.fx, self.fy = K_MODEL[0, 0] * 1280 / W, K_MODEL[1, 1] * 720 / H
            self.cx, self.cy = pw / 2, ph / 2                 # mirror-padded plate is centred on the original
        v, u = np.mgrid[0:H:2, 0:W:2].astype(np.float32)           # half resolution, bilinear sampled and upscaled
        d = np.stack([(u - K_MODEL[0, 2]) / K_MODEL[0, 0], (v - K_MODEL[1, 2]) / K_MODEL[1, 1], np.ones_like(u)], -1)
        self.rays = d / np.linalg.norm(d, axis=-1, keepdims=True)
        self.thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _load_plate():
        for name in (os.path.join("seed", "image.jpg"), "lake.jpg"):
            path = os.path.join(ASSETS, name)
            if not os.path.exists(path):
                continue
            try:
                surfs = pygame.image.load(path)
                if surfs.get_size() != (1280, 720):
                    surfs = pygame.transform.smoothscale(surfs, (1280, 720))
                w, h = surfs.get_size()
                rgb = np.frombuffer(pygame.image.tobytes(surfs, "RGB"), np.uint8).reshape(h, w, 3).astype(np.uint8)
                return np.pad(rgb, ((h, h), (w, w), (0, 0)), mode="reflect")
            except Exception:
                continue
        return None

    def start(self):
        self.thread.start()

    def set_prompt(self, name):
        self.prompt = name

    def apply_input(self, event):
        """Accept the same events as EngineFeed; the local feed only needs the prompt part."""
        if isinstance(event, dict) and event.get("prompt_sequence"):
            self._sequence.extend(p for p in event["prompt_sequence"] if isinstance(p, str))
            return
        prompt, _, _ = normalize_event(event)
        if prompt:
            self.set_prompt(prompt)

    def restart(self):
        """Start the world again from the first view. The chunk being made right now is thrown away."""
        self.session += 1
        self.storm = 0.0
        self._sequence.clear()
        self.planner = PosePlanner(self.planner.predict)
        self.buffer.clear()

    def stop(self):
        self.alive = False
        if self.thread.is_alive():
            self.thread.join(3)

    @staticmethod
    def _panorama(w=2048, h=1024, seed=4):
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        lon, lat = xx / w * 2 * np.pi, (0.5 - yy / h) * np.pi       # lat > 0 is up
        sky = np.clip(lat / 1.0, 0, 1)[..., None]
        img = (1 - sky) * np.array([238, 205, 170]) + sky * np.array([70, 120, 190])
        clouds = sum(np.sin(lon * f + rng.uniform(0, 6) + 2 * np.sin(lat * f * 1.7 + rng.uniform(0, 6))) / f ** .6
                     for f in (3, 5, 9, 17, 31))
        a = np.clip(clouds * .55, 0, 1)[..., None] * np.clip(lat * 4, 0, 1)[..., None]
        img = img * (1 - .7 * a) + 250 * .7 * a
        for k, (base, amp, col) in enumerate([(.10, .10, (150, 160, 185)), (.02, .09, (95, 115, 135)), (-.10, .08, (50, 75, 70))]):
            ridge = base + amp * sum(np.abs(np.sin(lon[0] * f / 2 + rng.uniform(0, 6))) / f ** .8 for f in (4, 9, 20, 43, 90)) / 1.4
            img = np.where((lat < ridge[None])[..., None], np.array(col) * (1 + .5 * np.clip(lat + .1, -.5, .5))[..., None], img)
        return np.clip(img, 0, 255).astype(np.uint8)

    def paint(self, R):
        d = self.rays @ R.T.astype(np.float32)
        if self.plate is not None:
            ph, pw = self.plate.shape[:2]
            z = np.maximum(d[..., 2], .08)
            x = self.fx * d[..., 0] / z + self.cx
            y = self.fy * d[..., 1] / z + self.cy
            x0, y0 = np.floor(x).astype(np.int32), np.floor(y).astype(np.int32)
            dx, dy = (x - x0)[..., None], (y - y0)[..., None]
            x1, y1 = np.clip(x0 + 1, 0, pw - 1), np.clip(y0 + 1, 0, ph - 1)
            x0, y0 = np.clip(x0, 0, pw - 1), np.clip(y0, 0, ph - 1)
            img = (self.plate[y0, x0].astype(np.float32) * (1 - dx) * (1 - dy)
                   + self.plate[y0, x1] * (1 - dx) * dy
                   + self.plate[y1, x0] * dx * (1 - dy)
                   + self.plate[y1, x1] * dx * dy)
        else:
            ph, pw = self.pano.shape[:2]
            x = ((np.arctan2(d[..., 0], d[..., 2]) / (2 * np.pi) + .5) * pw).astype(int) % pw
            y = np.clip(((np.arcsin(np.clip(d[..., 1], -1, 1)) / np.pi + .5) * ph).astype(int), 0, ph - 1)
            img = self.pano[y, x].astype(np.float32)
        if self.storm > 0:
            grey = img.mean(-1, keepdims=True) * np.array([.42, .48, .58])
            img = img * (1 - self.storm) + grey * self.storm
        return img.astype(np.uint8).repeat(2, 0).repeat(2, 1)

    def _run(self):
        while self.alive:
            t0, session = time.monotonic(), self.session
            if self._sequence:
                self.set_prompt(self._sequence.popleft())
            plan = self.planner.plan(*self.sample_input(), self.buffer.lateness)
            chunk = []
            for latent in self.planner.frames(plan, t0):
                storm_target = float(self.prompt in ("storm", "thunder"))
                self.storm += (storm_target - self.storm) * .25
                chunk.append([AIFrame(self.paint(R), R, t0, t) for R, t in latent])
            for i, frames in enumerate(chunk):
                due = t0 + DIT_S + DECODE_S * (i + 1) / LATENTS
                time.sleep(max(0, due - time.monotonic()))
                if session != self.session:
                    break
                for f in frames:
                    self.buffer.push(f)
            self.chunk_ms = (time.monotonic() - t0) * 1000
