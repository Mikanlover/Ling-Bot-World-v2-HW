"""Storm Rider on the real LingBot-World 2.0 engine (run on the RTX 5090 PC).

    .venv/bin/python storm-rider/play_live.py
    .venv/bin/python storm-rider/play_live.py --headless 130 --loop

Run from the repository root with the engine's venv (torch + the model weights); add moderngl once:
    .venv/bin/pip install moderngl
"""
import argparse
import os
import sys
import threading
import time

import moderngl
import numpy as np
import pygame

import camera
from camera import ZERO_CTRL
from engine_feed import SEED_DIR, EngineFeed, build_live_source, resolve_inputs
from feed import FrameBuffer
from game import autopilot
from main import App, MouseLook, held_labels, read_controls

HERE = os.path.dirname(os.path.abspath(__file__))


def default_engine_root():
    """The engine is either the parent directory (repo layout) or our sibling checkout."""
    parent = os.path.abspath(os.path.join(HERE, ".."))
    if os.path.isdir(os.path.join(parent, "lingbot")):
        return parent
    sibling = os.path.abspath(os.path.join(HERE, "..", "Ling-Bot-World-v2-HW"))
    if os.path.isdir(os.path.join(sibling, "lingbot")):
        return sibling
    return parent


def make_app(ctx, size, args):
    engine_root = os.path.abspath(args.engine_root)
    image, action_path, prompt, _ = resolve_inputs(engine_root, args.seed_dir, args.scene,
                                                   args.image, args.action_path, args.prompt)
    k = camera.intrinsics_from_file(os.path.join(action_path, "intrinsics.npy"))
    camera.K_MODEL[:] = k                       # warp and 3D projection use the seed's intrinsics
    app = App(ctx, size, seed=args.seed, feed=False)
    engine_feed = EngineFeed(app.buffer, app.sample_input, frame_num=args.frame_num,
                             chunk_size=args.chunk_size, predict=not args.no_predict)
    app.feed = engine_feed
    src, prompt = build_live_source(
        engine_root, engine_feed, scene=args.scene, seed_dir=args.seed_dir, image=image,
        action_path=action_path, prompt=prompt, frame_num=args.frame_num,
        chunk_size=args.chunk_size, seed=args.seed, ckpt_dir=args.ckpt_dir, assets_dir=args.assets_dir,
        decoder_gpu=args.decoder_gpu, loop=True, timing_tsv=args.timing_tsv)
    engine_feed.prompt = "calm"
    print(f"engine ready: {src.width}x{src.height} @ 16 fps, prompt: {prompt[:80]!r}", flush=True)
    return app


def stats_lines(app, keys=""):
    lines = app.stats(keys)
    lines.append(f"warmup dropped {app.feed.warmup_dropped}    frames seen {app.feed.frames_seen}")
    return lines


def play(args):
    pygame.init()
    for k, v in ((pygame.GL_CONTEXT_MAJOR_VERSION, 3), (pygame.GL_CONTEXT_MINOR_VERSION, 3),
                 (pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)):
        pygame.display.gl_set_attribute(k, v)
    size = (1280, 714)
    pygame.display.set_mode(size, pygame.OPENGL | pygame.DOUBLEBUF, vsync=1)
    pygame.display.set_caption("Storm Rider — live LingBot-World 2.0")
    ctx = moderngl.create_context()
    app = make_app(ctx, size, args)
    app.feed.start()
    clock, debug, t0 = pygame.time.Clock(), True, time.monotonic()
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
        if app.buffer.current is not None:
            app.update(dt, ctrl, k[pygame.K_SPACE])
        now = time.monotonic()
        app.fps = clock.get_fps()
        app.renderer.draw(ctx.screen, app.game, app.buffer.poll(now), now - t0, stats_lines(app, held_labels(k)), app.warp, debug)
        pygame.display.flip()
    look.stop()
    app.feed.stop()
    pygame.quit()


def headless(args):
    """Offscreen autopilot run: useful over SSH and for the 2-minute stability test."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    size = (1280, 714)
    ctx = moderngl.create_context(standalone=True, backend="egl")
    target = ctx.framebuffer([ctx.texture(size, 4)])
    app = make_app(ctx, size, args)
    app.feed.start()
    t_start = time.monotonic()
    while app.buffer.poll(time.monotonic()) is None:
        if app.feed.source is not None and app.feed.source.error is not None:
            raise SystemExit(f"engine error: {app.feed.source.error}")
        if time.monotonic() - t_start > 360:
            raise SystemExit("timed out waiting for the first generated chunk")
        time.sleep(.01)
    warmup_s = time.monotonic() - t_start
    print(f"warm-up {warmup_s:.1f} s; playing {args.headless} s", flush=True)
    shots = [float(x) for x in args.shots.split(",")] if args.shots else []
    if shots or args.demo:
        os.makedirs(args.demo or "shots_live", exist_ok=True)
    t0, last, draws = time.monotonic(), time.monotonic(), []
    runs = 0
    while time.monotonic() - t0 < args.headless:
        if app.game.state != "play":
            runs += 1
            print(f"run {runs}: {app.game.state} at {app.game.t:.1f} s, hp {app.game.hp}, rings {app.game.passed}/{len(app.game.rings)}, kills {app.game.kills}", flush=True)
            if not args.loop:
                break
            app.restart()
        now = time.monotonic()
        dt, last = min(.05, now - last), now
        if app.buffer.current is not None:          # a restarted world waits for its first frame
            ctrl, fire = autopilot(app.game)
            app.update(dt, ctrl, fire)
        else:
            ctrl, fire = ZERO_CTRL, False
        app.renderer.draw(target, app.game, app.buffer.poll(now), now - t0, stats_lines(app, "auto"))
        ctx.finish()
        draws.append((time.monotonic() - now) * 1000)
        app.fps = 1000 / max(16.7, np.mean(draws[-30:]))
        if shots and now - t0 >= shots[0]:
            img = pygame.image.frombytes(target.read(components=3), size, "RGB", True)
            pygame.image.save(img, os.path.join(args.demo or "shots_live", f"{int(now - t0):03d}s.png"))
            shots = shots[1:]
        time.sleep(max(0, 1 / 60 - (time.monotonic() - now)))
    b, g = app.buffer, app.game
    print(f"{g.state}: {g.t:.0f} s, hp {g.hp}, rings {g.passed}/{len(g.rings)}, kills {g.kills}")
    print(f"draw time median {np.median(draws):.1f} ms, p99 {np.percentile(draws, 99):.1f} ms | AI frames shown {b.shown}, "
          f"underruns {b.underruns}, dropped {b.dropped}, input to AI frame {np.mean(b.ages):.2f} s")
    rows = app.feed.source.timing_rows if app.feed.source is not None else []
    if rows:
        steady = [r["s_per_chunk"] for r in rows if r.get("s_per_chunk") == r.get("s_per_chunk")][-20:]
        if steady:
            print(f"engine s/chunk p50 {np.median(steady):.3f} (min {min(steady):.3f}, max {max(steady):.3f})")
    print(f"warm-up dropped {app.feed.warmup_dropped}, frames seen {app.feed.frames_seen}, engine error {app.feed.source.error}")
    app.feed.stop()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine-root", default=default_engine_root())
    p.add_argument("--scene", default="lake", help="engine example scene fallback when --seed-dir is absent")
    p.add_argument("--seed-dir", default=SEED_DIR, help="project seed dir (image.jpg, prompt.txt, intrinsics.npy)")
    p.add_argument("--image", default=None)
    p.add_argument("--action-path", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--frame-num", type=int, default=1201, help="frames per rollout (1201 = 75 s at 16 fps; one run is 56 s)")
    p.add_argument("--chunk-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--assets-dir", default=None)
    p.add_argument("--decoder-gpu", type=int, default=None)
    p.add_argument("--timing-tsv", default=None)
    p.add_argument("--no-predict", action="store_true")
    p.add_argument("--headless", type=float, default=None, metavar="SECONDS")
    p.add_argument("--loop", action="store_true", help="restart the game automatically when a run ends (stability test)")
    p.add_argument("--shots", default=None, help="comma-separated times (s) to save screenshots in --headless")
    p.add_argument("--demo", default=None, help="folder for headless screenshots")
    a = p.parse_args()
    headless(a) if a.headless is not None else play(a)
