"""Build the AI-dragon seed image the way the upstream repo's examples/05 dragon does it.

The world model only draws a dragon if the first frame already contains one (the upstream dragon
example ships a rider-POV dragon image + a prompt that keeps it fixed at the frame centre). Here
we composite our own photographic dragon cutout (`assets/dragon_fg.png`) onto our lake seed
(`assets/seed/image.jpg`) and write the matching prompt, so in live mode the model generates and
animates the dragon itself instead of us overlaying a 2D cutout.

    python tools/make_dragon_seed.py
    python tools/make_dragon_seed.py --scene assets/seed/image.jpg --dragon assets/dragon_fg.png
"""
import argparse
import os
import shutil

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(HERE, "assets")

DRAGON_PROMPT = (
    "This is a first-person-view video from the perspective of a rider gripping the reins of a large, "
    "emerald-green scaled dragon flying over a calm alpine lake toward a distant snow-capped mountain range "
    "and dark evergreen forest. The dragon's long neck, horned head, and the rider's leather-gloved hands "
    "remain at the exact center of the frame at constant size and distance, while the lake, forest and "
    "mountains glide smoothly past below. Photorealistic, cinematic film still quality, crisp scales and "
    "leather detail. Neither the dragon nor the rider moves on their own; the flight controls are the only "
    "source of camera motion. With no input, the rider holds the reins steady and the dragon maintains a "
    "smooth gliding posture."
)


def build(scene_path, dragon_path, out_dir, size=(1920, 1080)):
    scene = Image.open(scene_path).convert("RGB").resize(size, Image.LANCZOS)
    dragon = Image.open(dragon_path).convert("RGBA").resize(size, Image.LANCZOS)
    scene.paste(dragon, (0, 0), dragon)
    os.makedirs(out_dir, exist_ok=True)
    scene.save(os.path.join(out_dir, "image.jpg"), quality=95)
    src_intr = os.path.join(os.path.dirname(scene_path), "intrinsics.npy")
    if os.path.isfile(src_intr):
        shutil.copyfile(src_intr, os.path.join(out_dir, "intrinsics.npy"))
    with open(os.path.join(out_dir, "prompt.txt"), "w") as f:
        f.write(DRAGON_PROMPT + "\n")
    # A dummy poses.npy keeps resolve_inputs/offline clip happy; live mode replaces it per chunk.
    if not os.path.isfile(os.path.join(out_dir, "poses.npy")):
        np.save(os.path.join(out_dir, "poses.npy"), np.tile(np.eye(4, dtype=np.float32), (961, 1, 1)))
    return scene


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default=os.path.join(ASSETS, "seed", "image.jpg"))
    p.add_argument("--dragon", default=os.path.join(ASSETS, "dragon_fg.png"))
    p.add_argument("--out", default=os.path.join(ASSETS, "seed_dragon"))
    a = p.parse_args()
    build(a.scene, a.dragon, a.out)
    print(f"wrote {a.out}/image.jpg, intrinsics.npy, prompt.txt")
