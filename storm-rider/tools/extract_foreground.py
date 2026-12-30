"""Turn a generated/transparent dragon foreground into assets/dragon_fg.png (1280x720 RGBA).

Usage:
    python tools/extract_foreground.py path/to/dragon.png
    python tools/extract_foreground.py path/to/dragon.jpg --key green --tol 0.10 --soft 0.08
    python tools/extract_foreground.py path/to/dragon.jpg --key auto

If the source already has a real alpha channel (transparent PNG), it is only resized/cropped to 1280x720.
Otherwise the background is keyed out: presets green / magenta / white / black, or --bg R,G,B.
"""
import argparse
import os
import sys

import numpy as np
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(os.path.dirname(HERE), "assets")


def load_rgba(path):
    surf = pygame.image.load(path)
    w, h = surf.get_size()
    arr = np.frombuffer(pygame.image.tobytes(surf, "RGBA"), np.uint8).reshape(h, w, 4).astype(np.float32) / 255.0
    return arr


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def key_background(rgb, key="auto", tol=0.12, soft=0.10, bg=None):
    """Returns alpha [0,1] and despilled rgb from an opaque RGB image."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if key == "auto":
        corners = np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3),
                                  rgb[-8:, :8].reshape(-1, 3), rgb[-8:, -8:].reshape(-1, 3)])
        bg = np.median(corners, axis=0)
        if bg[1] > bg[0] + 0.12 and bg[1] > bg[2] + 0.12:
            key = "green"
        elif bg[0] > bg[1] + 0.12 and bg[2] > bg[1] + 0.12:
            key = "magenta"
        elif bg.min() > 0.82:
            key = "white"
        elif bg.max() < 0.16:
            key = "black"
        else:
            key = "color"
    if key == "green":
        score = g - np.maximum(r, b)                # green screen dominance (high = background)
        alpha = 1.0 - smoothstep(tol, tol + soft, score)
        spill = np.clip(score - 0.02, 0.0, 1.0)     # despill only pixels with green dominance
        g2 = g - spill * np.maximum(0.0, g - (np.maximum(r, b) + 0.08))
        rgb = np.stack([r, g2, b], -1)
    elif key == "magenta":
        score = np.minimum(r, b) - g                # magenta screen dominance (high = background)
        alpha = 1.0 - smoothstep(tol, tol + soft, score)
        spill = np.clip(score - 0.02, 0.0, 1.0)
        r2 = r - spill * np.maximum(0.0, r - (g + 0.08))
        b2 = b - spill * np.maximum(0.0, b - (g + 0.08))
        rgb = np.stack([r2, g, b2], -1)
    elif key in ("white", "black"):
        target = np.array([1.0, 1.0, 1.0] if key == "white" else [0.0, 0.0, 0.0], np.float32)
        dist = np.max(np.abs(rgb - target), axis=-1)
        alpha = smoothstep(tol, tol + soft, dist)
    else:                                           # generic solid-colour distance
        if bg is None:
            bg = np.median(rgb.reshape(-1, 3), axis=0)
        dist = np.linalg.norm(rgb - np.asarray(bg, np.float32), axis=-1)
        alpha = smoothstep(tol, tol + soft, dist)
    return np.clip(alpha, 0, 1), np.clip(rgb, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", help="source image (PNG with alpha, or solid-background JPG/PNG)")
    p.add_argument("-o", "--out", default=os.path.join(ASSETS, "dragon_fg.png"))
    p.add_argument("--key", default="auto", choices=["auto", "green", "magenta", "white", "black", "color"])
    p.add_argument("--bg", default=None, help="background colour R,G,B for --key color (0-1 floats)")
    p.add_argument("--tol", type=float, default=0.12)
    p.add_argument("--soft", type=float, default=0.10)
    p.add_argument("--size", default="1280x720", help="output size WxH (default 1280x720)")
    a = p.parse_args()
    if not os.path.exists(a.src):
        sys.exit(f"no such file: {a.src}")
    pygame.init()
    rgba = load_rgba(a.src)
    alpha_in = rgba[..., 3]
    has_alpha = alpha_in.min() < 0.05 and (alpha_in < 0.5).mean() > 0.05
    if has_alpha:
        out_rgba = rgba.copy()
        print(f"using existing alpha (transparent pixels: {100 * (alpha_in < 0.5).mean():.1f}%)")
    else:
        bg = None
        if a.bg:
            bg = np.array([float(v) / (255.0 if max(float(v) for v in a.bg.split(",")) > 1 else 1.0) for v in a.bg.split(",")], np.float32)
        alpha, rgb = key_background(rgba[..., :3], a.key, a.tol, a.soft, bg)
        out_rgba = np.dstack([rgb, alpha])
        print(f"keyed background with --key {a.key}: opaque {100 * (alpha > 0.9).mean():.1f}%")
    out_rgba = (np.clip(out_rgba, 0, 1) * 255).astype(np.uint8)
    surf = pygame.image.frombytes(out_rgba.tobytes(), (out_rgba.shape[1], out_rgba.shape[0]), "RGBA")
    w, h = [int(v) for v in a.size.lower().split("x")]
    if surf.get_size() != (w, h):
        surf = pygame.transform.smoothscale(surf, (w, h))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    pygame.image.save(surf, a.out)
    print(f"wrote {a.out} ({surf.get_width()}x{surf.get_height()})")


if __name__ == "__main__":
    main()
