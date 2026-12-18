# Generating a new dragon foreground

Goal: a first-person rider POV image on a clean background so it can be cut out and composited
over the neural world stream. The model never draws the dragon; this image is only our 2D
foreground layer.

## Requirements

- 16:9, at least 1280x720 (1920x1080 preferred)
- Camera position: mounted on the rider's chest/saddle, looking forward over the dragon's neck
- Foreground fills the bottom/edges: two arms with leather gloves gripping reins, dragon's scaled
  neck and horned head pointing forward in the center, large leathery wings framing left and right
- Clean background: transparent PNG (best) or solid chroma green / magenta / white (no sky or
  landscape) — the extractor keys it out
- Keep the center/upper-middle relatively clear so rings and orbs stay visible
- Photorealistic, cinematic daylight; avoid text/logos/watermarks

## Prompt A — first-person POV, chroma background

> First-person POV shot from the saddle of a flying dragon: two forearms in worn brown leather
> gloves grip leather reins in the lower foreground; the dragon's long green-scaled neck and
> horned head stretch forward in the center; huge leathery wings spread across the left and right
> edges; photorealistic cinematic film still, sharp scales and leather detail, bright daylight;
> isolated on a flat uniform bright green chroma-key background, no sky, no clouds, no landscape,
> no text, 16:9.

## Prompt B — chase-cam style (also works if placed at the bottom of frame)

> Rear view of a rider on a huge emerald-scaled dragon flying forward, seen from just above and
> behind the rider's shoulders: the dragon's neck, horned head and vast bat-like wings spread
> ahead, rider's gloved hands on reins visible; photorealistic fantasy film still, cinematic
> lighting; isolated on a flat solid green screen background, no landscape, no sky, 16:9.

## Processing

```bash
# transparent PNG
python tools/extract_foreground.py path/to/dragon.png
# green-screen JPG/PNG
python tools/extract_foreground.py path/to/dragon.jpg --key green --tol 0.10 --soft 0.08
# anything else: inspect the preview and tune --tol / --soft, or --key white / black / magenta
```

`assets/dragon_fg.png` is picked automatically by `render.py`; the old 3-layer example cutout
stays as a fallback until you remove it.
