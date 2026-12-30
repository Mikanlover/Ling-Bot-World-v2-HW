"""Storm Rider. Run: python main.py            (window)
                python main.py --demo shots   (no window: autopilot plays, screenshots are saved)
"""
import argparse
import math
import os
import threading
import time

import moderngl
import numpy as np
import pygame

import camera
from camera import ZERO_CTRL
from feed import FakeFeed, FrameBuffer
from game import Game, autopilot
from render import Renderer

MOUSE_SENS = math.radians(0.12)        # view rotation per mouse pixel


def read_controls(k, mouse_dx, mouse_dy, dt):
    """Keyboard state + mouse motion this frame -> (throttle, strafe, roll, yaw_rate, pitch_rate).

    W/S speed, A/D side-slip, Q/E bank, mouse looks (yaw/pitch). Rates are per second so the pose
    planner can roll them forward over the latency."""
    throttle = float((k[pygame.K_w] or k[pygame.K_UP]) - (k[pygame.K_s] or k[pygame.K_DOWN]))
    if k[pygame.K_LSHIFT] or k[pygame.K_RSHIFT]:
        if throttle >= 0:                  # Shift: full speed; W + Shift: sprint beyond MAX_SPEED
            throttle += 1.0
    strafe = float((k[pygame.K_d] or k[pygame.K_RIGHT]) - (k[pygame.K_a] or k[pygame.K_LEFT]))
    roll = float(k[pygame.K_e] - k[pygame.K_q])
    dt = max(dt, 1e-3)
    yaw_rate = max(-camera.FlightCamera.MAX_YAW_RATE,
                   min(camera.FlightCamera.MAX_YAW_RATE, mouse_dx * MOUSE_SENS / dt))
    pitch_rate = max(-camera.FlightCamera.MAX_PITCH_RATE,
                     min(camera.FlightCamera.MAX_PITCH_RATE, -mouse_dy * MOUSE_SENS / dt))
    return (throttle, strafe, roll, yaw_rate, pitch_rate)


def held_labels(k):
    w, s = k[pygame.K_w] or k[pygame.K_UP], k[pygame.K_s] or k[pygame.K_DOWN]
    a, d = k[pygame.K_a] or k[pygame.K_LEFT], k[pygame.K_d] or k[pygame.K_RIGHT]
    return " ".join(n for n, on in (("fast", w), ("slow", s), ("left", a), ("right", d),
                                     ("SPRINT", k[pygame.K_LSHIFT] or k[pygame.K_RSHIFT]),
                                     ("bankL", k[pygame.K_q]), ("bankR", k[pygame.K_e]),
                                     ("FIRE", k[pygame.K_SPACE])) if on)


class MouseLook:
    """Relative mouse look that works on mainline pygame.

    `pygame.mouse.set_relative_mode` only exists in pygame-ce, so instead we grab the input, hide
    the cursor and warp the pointer back to the window centre every frame. The motion event that
    the warp itself produces lands exactly on the centre and is filtered out; only real motion
    counts. Use `on_motion(e)` for every MOUSEMOTION event and `take()` once per frame."""

    def __init__(self, size):
        self.center = (size[0] // 2, size[1] // 2)
        self.dx = self.dy = 0.0
        self.active = False

    def start(self):
        try:
            pygame.event.set_grab(True)
            pygame.mouse.set_visible(False)
            pygame.mouse.set_pos(self.center)
            self.active = True
        except pygame.error:
            self.active = False

    def on_motion(self, event):
        if self.active and event.pos != self.center:
            self.dx, self.dy = self.dx + event.rel[0], self.dy + event.rel[1]

    def take(self):
        """Mouse motion in pixels since the last call; re-centres the pointer for the next one."""
        dx, dy = self.dx, self.dy
        self.dx = self.dy = 0.0
        if self.active:
            try:
                pygame.mouse.set_pos(self.center)
            except pygame.error:
                self.active = False
        return dx, dy

    def stop(self):
        if self.active:
            try:
                pygame.event.set_grab(False)
                pygame.mouse.set_visible(True)
                pygame.mouse.set_pos(self.center)
            except pygame.error:
                pass
            self.active = False


class App:
    def __init__(self, ctx, size, predict=True, seed=1, feed=None, frame_size=None):
        self.game, self.buffer, self.lock = Game(seed), FrameBuffer(prefill=2), threading.Lock()
        self.ctrl, self.warp = ZERO_CTRL, True
        self.feed = FakeFeed(self.buffer, self.sample_input, predict) if feed is None else feed
        self.game.ai_dragon = getattr(self.feed, "ai_dragon", False)
        self.renderer = Renderer(ctx, size, frame_size=frame_size or (camera.W, camera.H))
        self.fps, self.frame_ms = 0.0, []

    def sample_input(self):
        """Called by the model thread at the start of each chunk."""
        with self.lock:
            return self.game.cam.predicted(0.0, self.ctrl), self.ctrl

    def update(self, dt, ctrl, fire):
        """Advance the dragon one frame.

        ctrl = (throttle, strafe, roll, yaw_rate, pitch_rate): W/S speed, A/D side-slip, Q/E bank,
        mouse yaw/pitch rates in rad/s (see read_controls). It is also what the model's pose planner
        rolls forward over the AI latency, so the future view is predicted from the held controls.
        """
        with self.lock:
            if self.game.cinematic or self.game.state != "play":   # AI landing / end card: no control
                ctrl, fire = ZERO_CTRL, False
            self.ctrl = ctrl
            if fire:
                self.game.shoot()
            self.game.step(dt, ctrl)
            events, self.game.events = self.game.events, []
        for e in events:
            apply = getattr(self.feed, "apply_input", None)
            if apply is not None:
                apply(e)
            elif isinstance(e, str) and e.startswith("prompt:"):
                self.feed.set_prompt(e[7:])

    def restart(self):
        """New game and new AI world. The game waits until the first new frame arrives."""
        with self.lock:
            self.game.reset()
            self.feed.restart()
            if self.feed is not False:
                self.feed.set_prompt("calm")

    def stats(self, keys=""):
        b, c = self.buffer, self.game.cam
        return [f"screen   {self.fps:5.1f} FPS", f"AI video   {b.fps():.1f} FPS", f"chunk   {self.feed.chunk_ms:5.0f} ms",
                f"input to AI frame   {np.mean(b.ages) if b.ages else 0:.2f} s", f"buffer   {b.depth():2d} frames",
                f"underruns   {b.underruns}    dropped   {b.dropped}", f"prompt   {self.feed.prompt}",
                f"speed {c.speed:4.1f}  pitch {math.degrees(c.pitch):+3.0f}  bank {math.degrees(c.roll):+3.0f}",
                f"warp   {'on' if self.warp else 'OFF'}    keys   {keys}"]


def play(args):
    pygame.init()
    for k, v in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                 (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)):
        pygame.display.gl_set_attribute(k, v)
    size = (1280, 714)
    pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF, vsync=1)
    pygame.display.set_caption("Storm Rider")
    ctx = moderngl.create_context()
    app, clock, debug, t0 = App(ctx, size), pygame.time.Clock(), True, time.monotonic()
    app.feed.start()
    look = MouseLook(size)
    look.start()                                       # grabbed pointer steers yaw/pitch, no cursor
    running = True
    while running:
        dt = min(.05, clock.tick(60) / 1000)
        for e in pygame.event.get():
            if e.type == pygame.QUIT or e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE:
                running = False
            elif e.type == pygame.MOUSEMOTION:
                look.on_motion(e)
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_r:
                    app.restart()
                elif e.key == pygame.K_F1:
                    debug = not debug
                elif e.key == pygame.K_F2:
                    app.warp = not app.warp
        k = pygame.key.get_pressed()
        mouse_dx, mouse_dy = look.take()
        ctrl = read_controls(k, mouse_dx, mouse_dy, dt)
        if app.buffer.current is not None:             # the game waits for the first AI frame
            app.update(dt, ctrl, k[pygame.K_SPACE])
        now = time.monotonic()
        app.fps = clock.get_fps()
        app.renderer.draw(ctx.screen, app.game, app.buffer.poll(now), now - t0, app.stats(held_labels(k)), app.warp, debug)
        pygame.display.flip()
    look.stop()
    app.feed.stop()
    pygame.quit()


def demo(args):
    """Real time, like a real session, but offscreen and played by the autopilot."""
    os.makedirs(args.demo, exist_ok=True)
    ctx, size = moderngl.create_context(standalone=True, backend="egl"), (1280, 714)
    app = App(ctx, size)
    target = ctx.framebuffer([ctx.texture(size, 4)])
    app.feed.start()
    while app.buffer.poll(time.monotonic()) is None:
        time.sleep(.01)
    shots, t0, last, draws = [float(x) for x in args.shots.split(",")], time.monotonic(), time.monotonic(), []
    while app.game.state == "play" and time.monotonic() - t0 < args.seconds:
        now = time.monotonic()
        dt, last = min(.05, now - last), now
        ctrl, fire = autopilot(app.game)
        app.update(dt, ctrl, fire)
        app.renderer.draw(target, app.game, app.buffer.poll(now), now - t0, app.stats("auto"))
        ctx.finish()
        draws.append((time.monotonic() - now) * 1000)
        app.fps = 1000 / max(16.7, np.mean(draws[-30:]))
        if shots and now - t0 >= shots[0] or app.game.state != "play":
            name = f"{int(now - t0):03d}s.png"
            img = pygame.image.frombytes(target.read(components=3), size, "RGB", True)
            pygame.image.save(img, os.path.join(args.demo, name))
            shots = shots[1:]
        time.sleep(max(0, 1 / 60 - (time.monotonic() - now)))
    app.feed.stop()
    b, g = app.buffer, app.game
    print(f"{g.state}: {g.t:.0f} s, hp {g.hp}, rings {g.passed}, kills {g.kills}")
    print(f"draw time median {np.median(draws):.1f} ms, p99 {np.percentile(draws, 99):.1f} ms | AI frames shown {b.shown}, "
          f"underruns {b.underruns}, dropped {b.dropped}, input to AI frame {np.mean(b.ages):.2f} s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", metavar="FOLDER", help="no window: autopilot plays and screenshots go here")
    p.add_argument("--seconds", type=float, default=200)
    p.add_argument("--shots", default="4,9,30,75,100", help="screenshot times in the demo")
    a = p.parse_args()
    demo(a) if a.demo else play(a)
