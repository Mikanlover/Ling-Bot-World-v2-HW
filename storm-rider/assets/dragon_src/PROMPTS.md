# Generating a new dragon foreground

Goal: a first-person rider POV image on a clean background so it can be cut out and composited over
the neural world stream. The LingBot video model never draws the dragon; this image is only our 2D
foreground layer.

## Recommended setup

- 16:9, 1280×720 or larger (1920×1080 preferred)
- **Background: flat solid pure magenta `#FF00FF`** — best for our green dragon because magenta never
  appears in the scales/leather, so the keyer won't eat the dragon. Transparent PNG is also great.
  Green screen works too, but risks keying through green scales.
- No shadows/gradients on the background; flat even studio/chroma lighting
- Generate 3–4 variations, pick the ones with the correct POV and clean silhouette

## Prompt A — first-person POV (main prompt, copy-paste)

> First-person POV shot from the saddle of a flying dragon: two human forearms in worn dark-brown
> leather gloves grip leather reins across the lower foreground; the dragon's long emerald-green
> scaled neck and horned head extend forward in the lower center; huge leathery bat-like wings
> spread across the left and right edges of the frame; photorealistic cinematic film still, sharp
> scales and leather detail, natural daylight; composed so the upper half of the frame is open
> empty space above the dragon; isolated on a completely flat solid pure magenta chroma-key
> background (#FF00FF), no sky, no clouds, no landscape, no shadows on the background, no text,
> no watermark, 16:9.

## Prompt B — chase-cam / rear view (alternative)

> Rear view of a rider on a huge emerald-scaled dragon flying forward, seen from just above and
> behind the rider's shoulders: the dragon's long neck, horned head and vast leathery wings spread
> ahead, rider's gloved hands on leather reins visible at the bottom; photorealistic fantasy film
> still, cinematic daylight, upper half of the frame open; isolated on a flat solid pure magenta
> chroma-key background (#FF00FF), no landscape, no sky, no text, 16:9.

## Negative prompt (if your tool has one)

> landscape, mountains, sky, clouds, water, scenery, full body, third person, side view, dragon
> facing camera, rider face, helmet, multiple dragons, text, watermark, logo, blurry, motion blur,
> extra limbs, shadows on background, gradient background

## Tools

- **ChatGPT / Gemini / Google Imagen / Firefly:** paste Prompt A, ask for a 16:9 image, generate
  several variations. Don't ask for transparency; magenta background is easier.
- **Midjourney:** paste Prompt A, add `--ar 16:9 --style raw --v 6.1`, upscale the best 1–2.
- **Stable Diffusion / Flux (local or hosted):** Prompt A, 1280×720 or 1344×768, standard negative
  prompt from above.

## What to avoid

- Dragon facing the camera / full-body third-person / side view
- Background scenery behind the dragon (hard to key out)
- Dragon filling the whole frame (keep upper middle clear for rings and orbs)
- Watermarks, text, signatures, strong shadows on the background

## Where to put files

Save candidates as `storm-rider/assets/dragon_src/candidate_1.png` (or `.jpg`), etc.
Then we run:

```bash
# magenta screen (recommended)
python tools/extract_foreground.py assets/dragon_src/candidate_1.png --key magenta --tol 0.10 --soft 0.08
# transparent PNG
python tools/extract_foreground.py assets/dragon_src/candidate_1.png
```

This writes `assets/dragon_fg.png`, which `render.py` picks automatically; the old 3-layer example
cutout stays as fallback until replaced.
