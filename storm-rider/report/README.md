# Storm Rider technical report (CSC4140 Final Project, AI Option)

Build the 5-page SIGGRAPH-style PDF (two-column, letter, 5 pages):

```bash
python3 storm-rider/report/build_report.py
# -> storm-rider/report/Storm_Rider_Report.pdf
```

Dependencies: `matplotlib`, `Pillow`, `reportlab` (already present in the laptop environment).
The figures are generated into `report/figures/` by the same script.

## Before final submission

1. **Fill the live RTX 5090 table (Table 3 in the PDF).** Search the PDF/build script for `TODO`
   and replace with measured values from:
   ```bash
   .venv/bin/python storm-rider/play_live.py --headless 130 --loop --timing-tsv /tmp/storm_live.tsv
   ```
   Needed: steady s/chunk and as-played FPS, first-frame latency (cold/warm), HUD input-frame
   delay median/p95, draw time median/p99, peak VRAM during a 75 s rollout, underruns/dropped,
   2+ min continuous play result, prompt-switch timing. Do not estimate these values.
2. **Record the 2–3 minute 1.0x gameplay video** with HUD visible (not included in this draft).
3. **Fill AI_Usage_Log.md TODOs**: exact image generator/model used for the dragon candidates and
   any other coding assistants used by teammates.
4. **Update author list** in `build_report.py` if the team has more than one member.
5. Optional: add a real gameplay screenshot to replace/alongside Figure 2 (currently the seed
   frame) once recorded on the 5090.

## Files

- `build_report.py` — source of the report (text, tables, figures, layout)
- `Storm_Rider_Report.pdf` — compiled draft (5 pages)
- `figures/architecture.png` — system architecture diagram
- `figures/lag.png` — measured CPU lag study plot (from lag_study.py values)
- `figures/seed_dragon.jpg` — our composited AI-dragon seed
