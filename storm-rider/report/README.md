# Storm Rider technical report (CSC4140 Final Project, AI Option)

Build the 5-page SIGGRAPH-style PDF (two-column, letter, 5 pages):

```bash
python3 storm-rider/report/build_report.py
# -> storm-rider/report/Storm_Rider_Report.pdf
```

Dependencies: `matplotlib`, `Pillow`, `reportlab` (already present in the laptop environment).
The figures are generated into `report/figures/` by the same script.

## Before final submission

1. **Live RTX 5090 table (Table 3 in the PDF)** is filled from measured headless runs:
   `play_live.py --headless 130 --loop --timing-tsv /tmp/storm_live.tsv` (steady s/chunk, draw
   time, underruns/dropped, 2+ min loop) and a second 65 s run with `nvidia-smi` polling for
   peak VRAM. Re-run and update if the code or GPU changes.
2. **Record the 2–3 minute 1.0x gameplay video** with HUD visible (still not included in this
   repository draft).
3. **AI_Usage_Log.md** is complete: exact image generator/model for the dragon candidates was
   not recorded at generation time and is stated as such (prompts are in
   `assets/dragon_src/PROMPTS.md`); no other coding assistants are recorded.
4. **Update author list** in `build_report.py` if the team has more than one member.
5. Optional: add a real gameplay screenshot to replace/alongside Figure 2 (currently the seed
   frame) once recorded on the 5090.

## Files

- `build_report.py` — source of the report (text, tables, figures, layout)
- `Storm_Rider_Report.pdf` — compiled draft (5 pages)
- `figures/architecture.png` — system architecture diagram
- `figures/lag.png` — measured CPU lag study plot (from lag_study.py values)
- `figures/seed_dragon.jpg` — our composited AI-dragon seed
