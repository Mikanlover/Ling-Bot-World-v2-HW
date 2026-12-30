import copy
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from camera import *
from feed import AIFrame, FrameBuffer, PosePlanner
from game import (ASCEND_THUNDER_Y, Game, LANDING_GRACE_MARGIN, LANDING_T, N_RINGS, RING_R,
                  RINGS_TO_WIN, TIME_LIMIT, autopilot)


def project(K, X):
    p = K @ X
    return p[:2] / p[2]


def test_se3_inverse():
    T = se3(rotation(.4, -.2), [1, 2, 3])
    assert np.allclose(T @ se3_inverse(T), np.eye(4))


def test_directions():
    assert rotation(.1, 0)[0, 2] > 0 and rotation(0, .1)[1, 2] < 0     # right is +x, up is -y


def test_dragon_controls_full_six_dof():
    c = FlightCamera()
    # S lowers speed, W raises it, and the nose keeps carrying the dragon forward
    p0 = c.pos.copy()
    for _ in range(120):
        c.step(1 / 60, (-1.0, 0.0, 0.0, 0.0, 0.0))
    slow = c.speed
    for _ in range(240):
        c.step(1 / 60, (1.0, 0.0, 0.0, 0.0, 0.0))
    assert slow < c.CRUISE < c.speed and np.linalg.norm(c.pos - p0) > 10
    # A/D side-slips along the right axis without turning, Q/E banks, mouse turns yaw/pitch
    c = FlightCamera()
    c.step(1 / 60, (0.0, 1.0, 0.0, 0.0, 0.0))
    assert c.vx > 0 and c.R[:, 2] @ np.array([0, 0, 1.0]) > .99
    c = FlightCamera()
    for _ in range(60):
        c.step(1 / 60, (0.0, 0.0, 1.0, 0.0, 0.0))
    assert 0 < c.roll <= c.MAX_ROLL and abs(np.linalg.det(c.R) - 1) < 1e-6
    # banked forward axis is unchanged by roll
    assert np.allclose(c.R[:, 2], rotation(0, 0)[:, 2])
    c.step(1 / 60, (0.0, 0.0, 0.0, math.radians(30), 0.0))
    assert c.yaw > 0 and c.R[0, 2] > 0          # positive yaw rate turns right (nose -> +x)
    roll = c.roll
    c.step(1 / 60, (0.0, 0.0, 0.0, math.radians(30), 0.0))
    assert math.isclose(c.roll, roll)
    c.step(1 / 60, (0.0, 0.0, 0.0, 0.0, math.radians(20)))
    assert c.pitch > 0
    # Shift sprint is carried as throttle > 1 and reaches SPRINT_SPEED above MAX_SPEED
    c = FlightCamera()
    for _ in range(240):
        c.step(1 / 60, (1.5, 0.0, 0.0, 0.0, 0.0))
    assert c.MAX_SPEED < c.speed <= c.SPRINT_SPEED + 1e-6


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
    ctrl = (0.5, 0.4, 0.6, math.radians(20), math.radians(-10))
    for _ in range(30):
        c.step(1 / 60, ctrl)
    p = PosePlanner()
    R = np.eye(3)
    for _ in range(3):
        poses = p.model_poses(p.plan(c, ctrl))
        assert poses.shape == (4, 4, 4) and np.linalg.norm(poses[:, :3, 3], axis=1).max() <= 1.001
        for T in poses:
            R = R @ T[:3, :3]
    assert np.allclose(R, rotation(p.yaw, p.pitch, p.roll), atol=1e-5)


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
        ctrl, fire = policy(g)
        if fire:
            g.shoot()
        g.step(1 / 60, ctrl)
    return g


CLIMB = (0.0, 0.0, 0.0, 0.0, math.radians(30))


def test_game_can_be_won_and_lost():
    for seed in range(1, 6):
        g = run(autopilot, seed)
        assert g.state == "win" and "prompt:storm" in g.events, (seed, g.state, g.hp, g.passed)
        assert g.landed and any(isinstance(e, dict) and "landing" in e.get("prompt_sequence", [])
                                for e in g.events)
    assert run(lambda g: ((1.0, 1.0, 0.0, 0.0, 0.0), False), 1).state == "lose"


def test_ascending_thunder_emits_one_composite_input():
    g = Game(1)
    for _ in range(240):                   # climbing in calm weather does not trigger it
        g.step(1 / 60, CLIMB)
    assert g.cam.height > ASCEND_THUNDER_Y and not g.thunder
    assert not any(isinstance(e, dict) and e.get("prompt") == "thunder" for e in g.events)
    g.storm = True                         # ring-4 storm is running
    for _ in range(60):
        g.step(1 / 60, CLIMB)
        if g.thunder:
            break
    assert g.thunder
    events = [e for e in g.events if isinstance(e, dict) and e.get("prompt") == "thunder"]
    assert len(events) == 1 and events[0]["input_types"] == ["prompt", "camera_actions"]
    assert events[0]["camera_actions"] == {"steer": list(CLIMB), "chunks": 1}


def test_landing_zone_ends_the_run_and_missing_it_loses():
    g = Game(1)
    while g.state == "play" and not g.landing_active:
        ctrl, fire = autopilot(g)
        if fire:
            g.shoot()
        g.step(1 / 60, ctrl)
    assert g.landing_active and g.next_ring == len(g.rings) and g.passed >= RINGS_TO_WIN
    dist = float(np.linalg.norm(g.cam.pos - g.landing_zone["pos"]))
    assert g.landing_grace >= dist / g.cam.MIN_SPEED + LANDING_GRACE_MARGIN - 1e-6
    while g.state == "play" and not g.cinematic:
        ctrl, _ = autopilot(g)
        g.step(1 / 60, ctrl)
    assert g.cinematic and not g.landed and not g.landing_active
    # the player cannot steer or fire while the AI landing sequence runs
    g.shoot()
    assert not g.fireballs
    a, b = copy.deepcopy(g), copy.deepcopy(g)
    a.step(1 / 60, (1.0, 1.0, 1.0, 1.0, 1.0))
    b.step(1 / 60, (-1.0, -1.0, -1.0, -1.0, -1.0))
    assert np.allclose(a.cam.pos, b.cam.pos) and abs(a.cam.pitch - b.cam.pitch) < 1e-9
    while g.state == "play" and g.t < LANDING_T + 10:
        g.step(1 / 60, (1.0, 1.0, 1.0, 1.0, 1.0))
    assert g.state == "win" and g.landed and not g.storm
    ev = [e for e in g.events if isinstance(e, dict) and e.get("prompt_sequence")]
    assert len(ev) == 1 and ev[0]["prompt_sequence"] == ["landing", "landing_touch", "landed"]

    h = Game(1)
    while h.state == "play" and not h.landing_active:
        ctrl, _ = autopilot(h)
        h.step(1 / 60, ctrl)
    for _ in range(3600):                  # stay high and fly past the zone (normal + grace window)
        h.step(1 / 60, CLIMB)
        if h.state != "play":
            break
    assert h.state == "lose" and not h.landed


def test_time_limit_does_not_cancel_the_landing_cutscene():
    g = Game(1)
    while g.state == "play" and not g.cinematic:
        ctrl, _ = autopilot(g)
        g.step(1 / 60, ctrl)
    g.t = TIME_LIMIT - 0.1
    for _ in range(600):
        g.step(1 / 60, ZERO_CTRL)
        if g.state != "play":
            break
    assert g.state == "win" and g.landed


def test_landing_cutscene_locks_player_position():
    g = Game(1)
    while g.state == "play" and not g.cinematic:
        ctrl, _ = autopilot(g)
        g.step(1 / 60, ctrl)
    pos = g.cam.pos.copy()
    assert g.cam.locked and np.allclose(g.cam.predicted(2.0, ZERO_CTRL).pos, pos)
    for _ in range(600):
        g.step(1 / 60, (1.0, 1.0, 1.0, 1.0, 1.0))     # player input must not move the camera
        assert np.allclose(g.cam.pos, pos)
        if g.state != "play":
            break
    assert g.state == "win" and g.landed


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


def test_more_and_bigger_rings():
    assert N_RINGS == 12 and RINGS_TO_WIN == 7 and abs(RING_R - 6.0) < 1e-9


def test_mouse_look_ignores_the_recentre_warp():
    from main import MouseLook
    m = MouseLook((1280, 714))
    m.active = True                     # no display in tests: take()'s warp fails harmlessly
    warp = type("E", (), dict(pos=m.center, rel=(-400, 250)))()      # event produced by set_pos(center)
    move = type("E", (), dict(pos=(700, 350), rel=(5, -2)))()
    m.on_motion(warp)
    m.on_motion(move)
    assert m.take() == (5.0, -2.0)      # only the real motion counts
    assert m.take() == (0.0, 0.0)
