import copy
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera import *
from feed import AIFrame, FrameBuffer, PosePlanner
from game import ASCEND_THUNDER_Y, Game, LANDING_T, autopilot


def project(K, X):
    p = K @ X
    return p[:2] / p[2]


def test_se3_inverse():
    T = se3(rotation(.4, -.2), [1, 2, 3])
    assert np.allclose(T @ se3_inverse(T), np.eye(4))


def test_directions():
    assert rotation(.1, 0)[0, 2] > 0 and rotation(0, .1)[1, 2] < 0     # right is +x, up is -y


def test_warp_maps_a_far_point_between_views():
    Ra, Rb, d = rotation(.1, .05), rotation(.25, -.04), rotation(.2, 0)[:, 2]
    Kb = zoomed(K_MODEL, 1.3)
    q = warp_homography(Ra, Rb, K_MODEL, Kb) @ np.append(project(Kb, Rb.T @ d), 1)
    assert np.allclose(q[:2] / q[2], project(K_MODEL, Ra.T @ d))


def test_gl_projection_agrees_with_pinhole():
    X = np.array([1.0, -.5, 6])
    c = gl_projection(K_MODEL) @ np.append(X, 1)
    ndc = c[:3] / c[3]
    assert np.allclose([(ndc[0] + 1) * W / 2, (1 - ndc[1]) * H / 2], project(K_MODEL, X))
    assert -1 < ndc[2] < 1


def test_relative_poses_chain_to_the_planned_view():
    c = FlightCamera()
    for _ in range(30):
        c.step(1 / 60, 1, .5)
    p = PosePlanner()
    R = np.eye(3)
    for _ in range(3):
        poses = p.model_poses(p.plan(c, (1, .5)))
        assert poses.shape == (4, 4, 4) and np.linalg.norm(poses[:, :3, 3], axis=1).max() <= 1.001
        for T in poses:
            R = R @ T[:3, :3]
    assert np.allclose(R, rotation(p.yaw, p.pitch), atol=1e-5)


def test_buffer_paces_and_counts_underruns():
    b = FrameBuffer(prefill=2)
    f = lambda: AIFrame(None, None, 0.0)
    assert b.poll(0) is None
    b.push(f()); b.push(f())
    assert b.poll(0) is not None and b.shown == 1
    b.poll(.03); assert b.shown == 1
    b.poll(.07); assert b.shown == 2
    b.poll(.2); assert b.underruns == 1 and b.current is not None


def run(policy, seed):
    g = Game(seed)
    while g.state == "play" and g.t < 300:
        steer, fire = policy(g)
        if fire:
            g.shoot()
        g.step(1 / 60, steer)
    return g


def test_game_can_be_won_and_lost():
    for seed in range(1, 6):
        g = run(autopilot, seed)
        assert g.state == "win" and "prompt:storm" in g.events, (seed, g.state, g.hp, g.passed)
        assert g.landed and any(isinstance(e, dict) and "landing" in e.get("prompt_sequence", [])
                                for e in g.events)
    assert run(lambda g: ((1, 1), False), 1).state == "lose"


def test_ascending_thunder_emits_one_composite_input():
    g = Game(1)
    for _ in range(240):                   # climbing in calm weather does not trigger it
        g.step(1 / 60, (0.0, 1.0))
    assert g.cam.y > ASCEND_THUNDER_Y and not g.thunder
    assert not any(isinstance(e, dict) and e.get("prompt") == "thunder" for e in g.events)
    g.storm = True                         # ring-4 storm is running
    for _ in range(60):
        g.step(1 / 60, (0.0, 1.0))
        if g.thunder:
            break
    assert g.thunder
    events = [e for e in g.events if isinstance(e, dict) and e.get("prompt") == "thunder"]
    assert len(events) == 1 and events[0]["input_types"] == ["prompt", "camera_actions"]
    assert events[0]["camera_actions"] == {"steer": [0.0, 1.0], "chunks": 1}


def test_landing_zone_ends_the_run_and_missing_it_loses():
    g = Game(1)
    while g.state == "play" and not g.landing_active:
        steer, fire = autopilot(g)
        if fire:
            g.shoot()
        g.step(1 / 60, steer)
    assert g.landing_active and g.next_ring == len(g.rings) and g.passed >= 5
    while g.state == "play" and not g.cinematic:
        steer, _ = autopilot(g)
        g.step(1 / 60, steer)
    assert g.cinematic and not g.landed and not g.landing_active
    # the player cannot steer or fire while the AI landing sequence runs
    g.shoot()
    assert not g.fireballs
    a, b = copy.deepcopy(g), copy.deepcopy(g)
    a.step(1 / 60, (1.0, 1.0))
    b.step(1 / 60, (-1.0, -1.0))
    assert np.allclose(a.cam.pos, b.cam.pos) and abs(a.cam.pitch - b.cam.pitch) < 1e-9
    while g.state == "play" and g.t < LANDING_T + 10:
        g.step(1 / 60, (1.0, 1.0))
    assert g.state == "win" and g.landed and not g.storm
    ev = [e for e in g.events if isinstance(e, dict) and e.get("prompt_sequence")]
    assert len(ev) == 1 and ev[0]["prompt_sequence"] == ["landing", "landing_touch", "landed"]

    h = Game(1)
    while h.state == "play" and not h.landing_active:
        steer, _ = autopilot(h)
        h.step(1 / 60, steer)
    for _ in range(900):                   # stay high and fly past the zone
        h.step(1 / 60, (0.0, 1.0))
        if h.state != "play":
            break
    assert h.state == "lose" and not h.landed


def test_buffer_slows_down_for_a_slow_source_and_delay_stays_bounded():
    for source_fps, max_underruns in ((16.3, 0), (15.0, 1)):
        b, n = FrameBuffer(), 0
        for i in range(60 * 180):
            t = i / 60
            while n / source_fps <= t:
                b.push(AIFrame(None, None, t))
                n += 1
            b.poll(t)
        assert b.underruns <= max_underruns and b.dropped == 0 and b.depth() < 12, (source_fps, b.underruns, b.depth())
