"""How well does warping hide the model's delay? Simulated engine timing, no GPU needed.

For each mouse look rate, with and without pose prediction, reports the angle between the view the AI frame
was drawn for and the view on screen, and how much of the screen falls outside the AI frame.
"""
import math

import numpy as np

from camera import ZERO_CTRL, H, K_MODEL, W, Course, FlightCamera, warp_homography, zoomed
from feed import DECODE_S, DIT_S, LATENTS, AIFrame, FrameBuffer, PosePlanner

u, v = np.meshgrid(np.linspace(0, W, 40), np.linspace(0, H, 24))
P = np.stack([u.ravel(), v.ravel(), np.ones(u.size)])


def simulate(look_deg, predict, zoom, seconds=180, seed=0, dt=1 / 60):
    """Runs the game's own buffer and planner on a simulated clock.

    look_deg is the mouse look rate in deg/s (yaw, half of it in pitch); the player also works the
    throttle, side-slip and bank, changing direction every 0.4-2 s."""
    rng = np.random.default_rng(seed)
    cam, planner, buf = FlightCamera(Course(seed + 1, seconds + 20)), PosePlanner(predict), FrameBuffer()
    ctrl, t_turn, chunk_t, arriving, angles, holes = ZERO_CTRL, 0, 0, [], [], []
    Kn = zoomed(K_MODEL, zoom)
    for t in np.arange(0, seconds, dt):
        if t >= t_turn:                      # a player who changes direction every 0.4-2 s
            ctrl = (float(rng.choice([-1, 0, 1])), float(rng.choice([-1, 0, 1])), float(rng.choice([-1, 0, 1])),
                    math.radians(look_deg) * rng.choice([-1, 0, 0, 1]),
                    math.radians(look_deg * .5) * rng.choice([-1, 0, 0, 1]))
            t_turn = t + rng.uniform(.4, 2)
        if t >= chunk_t:
            plan = planner.plan(cam, ctrl, buf.lateness)
            for i, latent in enumerate(planner.frames(plan, t)):
                arriving.append((t + DIT_S + DECODE_S * (i + 1) / LATENTS, [AIFrame(None, R, t, tt) for R, tt in latent]))
            chunk_t = t + DIT_S + DECODE_S
        while arriving and arriving[0][0] <= t:
            for f in arriving.pop(0)[1]:
                buf.push(f)
        cam.step(dt, ctrl)
        shown = buf.poll(t)
        if shown is not None and t > 10:
            angles.append(math.degrees(math.acos(min(1, (np.trace(shown.R.T @ cam.R) - 1) / 2))))
            p = warp_homography(shown.R, cam.R, K_MODEL, Kn) @ P
            x, y = p[0] / p[2], p[1] / p[2]
            holes.append(100 * np.mean((p[2] <= 0) | (x < 0) | (x > W) | (y < 0) | (y > H)))
    return np.array(angles), np.array(holes), buf


if __name__ == "__main__":
    print("look  zoom predict | angle mean  p95 | screen uncovered mean  p95 | frames >5% uncovered | delay s | underruns")
    for look in (0, 10, 25, 40):
        for zoom in (1.15, 1.3):
            for predict in (False, True):
                a, h, b = simulate(look, predict, zoom)
                print(f"{look:3d}   {zoom}  {str(predict):7s}|   {a.mean():4.1f}   {np.percentile(a, 95):5.1f} |"
                      f"          {h.mean():4.1f}%  {np.percentile(h, 95):5.1f}%     |  {100 * np.mean(h > 5):4.0f}%   | {np.mean(b.ages):.2f} | {b.underruns}")
