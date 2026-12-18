# Seed image credit

- File: `image.jpg` (1920×1080 from the Pexels 2560 px download, already 16:9)
- Title: *A Mountains Near the Body of Water Under the Blue Sky and White Clouds*
- Photographer: Andrea Ngo
- Source: https://www.pexels.com/photo/a-mountains-near-the-body-of-water-under-the-blue-sky-and-white-clouds-11105560/
- License: Pexels License (free to use, attribution not required; credited here)
- Prompt: `prompt.txt` (written for Storm Rider)
- Intrinsics: `intrinsics.npy` (pinhole K for 832×480, matching the game camera; `poses.npy` is a dummy replaced by the game's pose provider)

Other seeds tried and rejected:
- Pexels 30175001 (karst valley): close mountains → rings felt detached, heavy detail/parallax stutter, storm prompt turned forest into lake.
- Pexels 28199251 (snow peaks above sea of clouds): model reinterpreted the cloud sea as blue water.
- Pexels 8356490 (sea of clouds): too much foreground detail/slope.
