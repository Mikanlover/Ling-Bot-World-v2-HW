import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera import H, W, Course, FlightCamera
from engine_feed import EngineFeed, prompt_library
from feed import AIFrame, FrameBuffer, normalize_event


class FakeSource:
    """Mimics LiveSource's frame/pose contract without torch or the engine."""

    def __init__(self, chunks=2, ready_after=0, delay=0.0):
        self.chunks, self.ready_after, self.delay = chunks, ready_after, delay
        self.ready = threading.Event()
        if ready_after == 0:
            self.ready.set()
        self.timing_rows = [dict(chunk=0, s_per_chunk=0.98)]
        self.frames_list = []
        self.closed = False

    def frames(self):
        for c in range(self.chunks):
            if c >= self.ready_after:
                self.ready.set()
            n = 13 if c == 0 else 16
            for i in range(n):
                rgb = np.full((H, W, 3), (c * 37 + i) % 256, np.uint8)
                self.frames_list.append((c, i, rgb))
                yield type("F", (), dict(chunk=c, idx=i, rgb=rgb, t_ready=time.monotonic(),
                                         chunk_gen_start=time.monotonic()))()
            if self.delay:
                time.sleep(self.delay)

    def close(self, timeout=10.0):
        self.closed = True


def camera():
    c = FlightCamera(Course(1))
    c.step(1 / 60, (0.5, 0.4, 0.3, 0.2, -0.1))
    return c


def test_pose_provider_returns_valid_chunk_poses_and_frame_plans():
    b = FrameBuffer()
    ctrl = [0.4, -0.3, 0.2, 0.15, -0.05]

    def sample_input():
        return camera(), tuple(ctrl)

    feed = EngineFeed(b, sample_input)
    p0 = feed.pose_provider(0, 4)
    assert p0.shape == (4, 4, 4) and p0.dtype == np.float32
    assert np.allclose(p0[0], np.eye(4))                       # first latent of a rollout is the anchor
    assert np.linalg.norm(p0[:, :3, 3], axis=1).max() <= 1.001 + 1e-6
    flat0, t0, local = feed.plans[0]
    assert local == 0 and len(flat0) == 13                     # 1 + 4 + 4 + 4 frames in the first chunk
    p1 = feed.pose_provider(1, 4)
    flat1, _, local = feed.plans[1]
    assert local == 1 and len(flat1) == 16
    assert not np.allclose(p1[0], np.eye(4))                   # later chunks move
    assert all(R.shape == (3, 3) for R, _ in flat1)
    assert all(abs(np.linalg.det(R) - 1) < 1e-5 for R, _ in flat1)


def test_consumer_tags_frames_with_the_planned_rotation_and_skips_warmup():
    b = FrameBuffer(prefill=1)
    src = FakeSource(chunks=3, ready_after=1, delay=0.01)
    feed = EngineFeed(b, lambda: (camera(), (0.0, 0.0, 0.0, 0.0, 0.0)))
    feed.attach(src)
    # emulate the engine: provider is called once per chunk before its frames are emitted
    orig_frames = src.frames

    def frames():
        for c in range(src.chunks):
            if c >= src.ready_after:
                src.ready.set()
            feed.pose_provider(c, 4)
            yield from _chunk_frames(c, src)
    src.frames = frames
    feed.start()
    feed._thread.join(3)
    with b.lock:
        q = list(b.q)
    # chunk 0 was before ready and dropped; chunk 1 (16) + chunk 2 (16) remain
    assert feed.warmup_dropped == 13
    assert len(q) == 32 and feed.frames_seen == 32
    assert all(isinstance(f, AIFrame) for f in q)
    flat1, _, _ = feed.plans[1]
    flat2, _, _ = feed.plans[2]
    expected = [flat1[i][0] for i in range(16)] + [flat2[i][0] for i in range(16)]
    assert all(np.allclose(f.R, R) for f, R in zip(q, expected))
    assert q[0].rgb.shape == (H, W, 3)
    assert feed.chunk_ms == 980.0


def _chunk_frames(c, src):
    n = 13 if c == 0 else 16
    for i in range(n):
        rgb = np.full((H, W, 3), (c * 37 + i) % 256, np.uint8)
        yield type("F", (), dict(chunk=c, idx=i, rgb=rgb, t_ready=time.monotonic(),
                                 chunk_gen_start=time.monotonic()))()


def test_restart_clears_buffer_and_drops_old_rollout_frames():
    b = FrameBuffer(prefill=1)
    b.push(AIFrame(None, None, 0.0))
    feed = EngineFeed(b, lambda: (camera(), (0.0, 0.0, 0.0, 0.0, 0.0)))
    feed.restart()
    assert b.depth() == 0 and feed._reset and feed._wait_reset


def test_provider_handles_chunk_id_reset_for_a_new_rollout():
    b = FrameBuffer()
    feed = EngineFeed(b, lambda: (camera(), (0.0, 0.0, 0.0, 0.0, 0.0)))
    feed.pose_provider(0, 4)
    feed.pose_provider(1, 4)
    yaw_before = feed.planner.yaw
    old = feed.planner
    feed.pose_provider(0, 4)                 # next rollout restarts planning from the seed view
    assert feed.planner is not old and yaw_before != 0.0
    assert feed._next_gid == 3 and len(feed.plans) == 3


def test_normalize_event_accepts_prompt_and_composite_forms():
    assert normalize_event("prompt:storm") == ("storm", None, 1)
    assert normalize_event({"prompt": "thunder"}) == ("thunder", None, 1)
    event = {"kind": "composite_input", "input_types": ["prompt", "camera_actions"], "prompt": "landing",
             "camera_actions": {"steer": [0.0, -0.8, 0.0, 0.2, -0.1], "chunks": 2}}
    assert normalize_event(event) == ("landing", (0.0, -0.8, 0.0, 0.2, -0.1), 2)
    assert normalize_event({"prompt": "thunder", "steer": [0.5, 1.0], "chunks": 1}) == ("thunder", (0.5, 1.0), 1)


def test_composite_provider_applies_prompt_and_camera_action_to_the_same_chunk():
    base_ctrl = (0.0, 0.0, 0.0, 0.0, 0.0)
    action = (1.0, 0.0, 0.0, 0.0, -0.5)

    def make_feed():
        feed = EngineFeed(FrameBuffer(), lambda: (camera(), base_ctrl))
        feed.prompts = prompt_library("base")
        feed.prompt_switch_available = True
        return feed

    feed = make_feed()
    seen = []
    plan = feed.planner.plan

    def record_plan(cam, ctrl, lateness=0.0):
        seen.append(tuple(ctrl))
        return plan(cam, ctrl, lateness)

    feed.planner.plan = record_plan
    feed.apply_input({"kind": "composite_input", "input_types": ["prompt", "camera_actions"],
                      "prompt": "thunder", "camera_actions": {"steer": list(action), "chunks": 2}})
    out0 = feed.composite_provider(0, 4)
    assert out0["input_types"] == ["prompt", "camera_poses"]
    assert out0["prompt"] == feed.prompts["thunder"] and out0["poses"].shape == (4, 4, 4)
    assert feed.prompt_provider(0) == feed.prompts["thunder"] and feed.prompt == "thunder"
    out1 = feed.composite_provider(1, 4)
    assert out1["poses"].shape == (4, 4, 4) and out1["prompt"] == feed.prompts["thunder"]
    out2 = feed.composite_provider(2, 4)       # camera action expired, prompt persists
    assert seen == [action, action, base_ctrl]
    assert feed.composite_provider(3, 4)["prompt"] == feed.prompts["thunder"]
    assert out2["poses"].shape == (4, 4, 4)
    assert feed.prompt_provider(1) == feed.prompts["thunder"]
    feed.set_prompt("calm")
    assert feed.composite_provider(4, 4)["prompt"] == feed.prompts["calm"]
    feed.restart()
    assert feed._camera_steer is None and not feed._pending and feed._prompt_name == "calm"


def test_prompt_sequence_advances_one_stage_per_chunk():
    feed = EngineFeed(FrameBuffer(), lambda: (camera(), (0.0, 0.0, 0.0, 0.0, 0.0)))
    feed.prompts = prompt_library("base")
    feed.prompt_switch_available = True
    feed.apply_input({"kind": "cutscene", "input_types": ["prompt_sequence"],
                      "prompt_sequence": ["landing", "landing_touch", "landed"]})
    got = [feed.composite_provider(i, 4)["prompt"] for i in range(3)]
    assert got == [feed.prompts[name] for name in ("landing", "landing_touch", "landed")]
    assert feed.composite_provider(3, 4)["prompt"] == feed.prompts["landed"]
    assert feed.prompt == "landed"
    feed.restart()
    assert not feed._sequence and feed._prompt_name == "calm"


def test_dragon_seed_and_ai_dragon_prompts():
    from engine_feed import DRAGON_SEED_DIR, prompt_library
    for name in ("image.jpg", "intrinsics.npy", "prompt.txt"):
        assert os.path.isfile(os.path.join(DRAGON_SEED_DIR, name)), name
    assert "dragon" in open(os.path.join(DRAGON_SEED_DIR, "prompt.txt")).read().lower()
    plain = prompt_library("base")
    dragon = prompt_library("base", ai_dragon=True)
    assert "dragon" not in plain["storm"].lower()
    assert "emerald-green dragon" in dragon["storm"] and "emerald-green dragon" in dragon["thunder"]
    assert "dragon's horned face" in dragon["landing"]

def test_output_size_scaling():
    from engine_feed import output_size
    assert output_size(1920, 1080) == (832, 464)
    for scale in (0.75, 0.6, 0.5):
        max_area = int(round(480 * 832 * scale * scale))
        w, h = output_size(1920, 1080, max_area=max_area)
        assert w % 8 == 0 and h % 8 == 0 and w * h < 832 * 464
