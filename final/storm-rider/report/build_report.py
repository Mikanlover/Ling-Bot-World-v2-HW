"""Build the Storm Rider technical report (CSC4140 Final Project, AI Option).

Run from the repository root:
    python3 storm-rider/report/build_report.py

Outputs:
    storm-rider/report/Storm_Rider_Report.pdf
    storm-rider/report/figures/*.png

Numbers labelled as measured are taken from the checked-in engine benchmark docs
(0.98 s/chunk, 16.1 FPS, 26.4 GB peak VRAM) or measured locally by the CPU games
(10-seed autopilot simulation, lag_study.py) and live RTX 5090 headless profiling runs
(Table 3).
"""
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(ROOT)
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                NextPageTemplate, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)


# ---------------------------------------------------------------- fonts
def _font(name, paths):
    for p in paths:
        if os.path.isfile(p):
            pdfmetrics.registerFont(TTFont(name, p))
            return name
    return "Times-Roman"


_LIB = "/usr/share/fonts/truetype/liberation"
F_SERIF = _font("LibSerif", [f"{_LIB}/LiberationSerif-Regular.ttf",
                             "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Regular.ttf"])
F_SERIF_B = _font("LibSerifB", [f"{_LIB}/LiberationSerif-Bold.ttf",
                                "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Bold.ttf"])
F_SERIF_I = _font("LibSerifI", [f"{_LIB}/LiberationSerif-Italic.ttf",
                                "/usr/share/fonts/liberation-serif-fonts/LiberationSerif-Italic.ttf"])
F_SANS = _font("LibSans", [f"{_LIB}/LiberationSans-Regular.ttf",
                           "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf"])
F_SANS_B = _font("LibSansB", [f"{_LIB}/LiberationSans-Bold.ttf",
                              "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf"])
F_MONO = _font("LibMono", [f"{_LIB}/LiberationMono-Regular.ttf",
                           "/usr/share/fonts/liberation-mono-fonts/LiberationMono-Regular.ttf"])
pdfmetrics.registerFontFamily("LibSerif", normal=F_SERIF, bold=F_SERIF_B, italic=F_SERIF_I,
                              boldItalic=F_SERIF_B)
pdfmetrics.registerFontFamily("LibSerifI", normal=F_SERIF_I, bold=F_SERIF_B, italic=F_SERIF_I,
                              boldItalic=F_SERIF_B)
pdfmetrics.registerFontFamily("LibSans", normal=F_SANS, bold=F_SANS_B, italic=F_SANS,
                              boldItalic=F_SANS_B)
pdfmetrics.registerFontFamily("LibSansB", normal=F_SANS_B, bold=F_SANS_B, italic=F_SANS_B,
                              boldItalic=F_SANS_B)
pdfmetrics.registerFontFamily("LibMono", normal=F_MONO, bold=F_MONO, italic=F_MONO,
                              boldItalic=F_MONO)


# ---------------------------------------------------------------- figures
def make_architecture():
    import textwrap
    fig, ax = plt.subplots(figsize=(6.4, 8.6), dpi=160)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14.2)
    ax.axis("off")

    boxes = [
        (12.9, "1  Input", "keys + mouse + Shift sprint", "#e8f1fb"),
        (11.3, "2  Game rules (60 Hz)", "rings, orbs, HP, landing, win/lose", "#eaf7ec"),
        (9.7, "3  EngineFeed + PosePlanner", "composite queue, pose prediction, frame tags", "#fff6df"),
        (8.1, "4  Patched LingBot-World 2.0", "pre-encoded prompts, DiT, KV cache, VAE", "#f3eaf7"),
        (6.5, "5  FrameBuffer ring buffer", "producer/consumer threads, prefill 2", "#e8f1fb"),
        (4.9, "6  Renderer (ModernGL, 60 Hz)", "residual warp, 3D sprites, shaders, HUD", "#eaf7ec"),
    ]
    for y, title, body, col in boxes:
        rect = FancyBboxPatch((0.15, y - 0.58), 6.4, 1.16, boxstyle="round,pad=0.05,rounding_size=0.1",
                              facecolor=col, edgecolor="#334455", linewidth=1.1)
        ax.add_patch(rect)
        ax.text(0.38, y + 0.28, title, fontsize=11.8, fontweight="bold", va="center", color="#1b2a3a")
        ax.text(0.38, y - 0.18, body, fontsize=9.0, va="center", color="#263442")
    for y0, y1 in [(12.30, 12.02), (10.70, 10.42), (9.10, 8.82), (7.50, 7.22), (5.90, 5.62)]:
        ax.annotate("", xy=(3.35, y1), xytext=(3.35, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#334455", lw=1.4))

    # prompt events side box, in its own column (no overlap with main flow)
    rect = FancyBboxPatch((6.85, 8.2), 3.0, 4.2, boxstyle="round,pad=0.05,rounding_size=0.1",
                          facecolor="#fff0f0", edgecolor="#aa5555", linewidth=1.0)
    ax.add_patch(rect)
    ax.text(7.0, 12.05, "Prompt events", fontsize=11.2, fontweight="bold", color="#7a2020", va="center")
    ptext = "\n".join(textwrap.wrap(
        "storm (ring 4)\nthunder (height > 2.4)\nlanding, landing_touch, landed\n"
        "pre-encoded; cross-attn swap", 26))
    ax.text(7.0, 10.15, ptext, fontsize=8.6, va="center", color="#5a2020", linespacing=1.3)
    ax.annotate("", xy=(6.55, 8.9), xytext=(6.85, 9.6),
                arrowprops=dict(arrowstyle="-|>", color="#aa5555", lw=1.2))
    ax.text(5.0, 0.5, "AI Option  |  Storm Rider  |  1.3B causal fast world model",
            fontsize=9.0, ha="center", color="#555555")
    fig.savefig(os.path.join(FIG, "architecture.png"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_lag_plot():
    rates = [0, 10, 25, 40]
    no_pred = [6.1, 9.8, 20.8, 32.6]
    pred = [5.2, 8.8, 18.3, 27.3]
    fig, ax = plt.subplots(figsize=(4.4, 3.0), dpi=160)
    ax.plot(rates, no_pred, "o-", label="no prediction", color="#b04a4a", lw=1.6, ms=4)
    ax.plot(rates, pred, "s-", label="pose prediction", color="#2f6fb3", lw=1.8, ms=4)
    ax.set_xlabel("Mouse look rate (deg/s)", fontsize=8.5)
    ax.set_ylabel("Screen outside AI frame (%)", fontsize=8.5)
    ax.set_xticks(rates)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, frameon=False)
    ax.set_title("lag_study.py simulation (1.38 s display delay, zoom 1.3)", fontsize=8.5)
    ax.tick_params(labelsize=7.8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "lag.png"), facecolor="white")
    plt.close(fig)


def make_seed_figure():
    from PIL import Image as PILImage
    src = os.path.join(ROOT, "assets", "seed_dragon", "image.jpg")
    dst = os.path.join(FIG, "seed_dragon.jpg")
    if os.path.isfile(src):
        im = PILImage.open(src).convert("RGB").resize((1280, 720), PILImage.LANCZOS)
        im.save(dst, quality=92)


# ---------------------------------------------------------------- styles
BODY = ParagraphStyle("body", fontName="LibSerif", fontSize=9.1, leading=11.4,
                      alignment=TA_JUSTIFY, spaceAfter=4.2)
SMALL = ParagraphStyle("small", fontName="LibSerif", fontSize=8.1, leading=10.0,
                       alignment=TA_JUSTIFY, spaceAfter=2.5)
ABSTRACT = ParagraphStyle("abstract", fontName="LibSerif", fontSize=8.35, leading=10.3,
                          alignment=TA_JUSTIFY, leftIndent=14, rightIndent=14)
TITLE = ParagraphStyle("title", fontName="LibSansB", fontSize=15.5, leading=18.5,
                       alignment=TA_CENTER, spaceAfter=5)
AUTHOR = ParagraphStyle("author", fontName="LibSerif", fontSize=9.8, leading=12,
                        alignment=TA_CENTER, spaceAfter=2)
H1 = ParagraphStyle("h1", fontName="LibSansB", fontSize=10.3, leading=12.5,
                    spaceBefore=8, spaceAfter=3.5, textColor=colors.HexColor("#1b2a3a"))
H2 = ParagraphStyle("h2", fontName="LibSansB", fontSize=8.9, leading=11,
                    spaceBefore=5, spaceAfter=2, textColor=colors.HexColor("#1b2a3a"))
CAP = ParagraphStyle("cap", fontName="LibSerifI", fontSize=7.6, leading=9.2,
                     alignment=TA_CENTER, spaceBefore=2, spaceAfter=6,
                     textColor=colors.HexColor("#333333"))
CELL = ParagraphStyle("cell", fontName="LibSerif", fontSize=7.2, leading=8.8)
CELLB = ParagraphStyle("cellb", fontName="LibSansB", fontSize=7.2, leading=8.8,
                       textColor=colors.HexColor("#1b2a3a"))
REF = ParagraphStyle("ref", fontName="LibSerif", fontSize=7.8, leading=9.6,
                     alignment=TA_LEFT, spaceAfter=2.2)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=10, bulletIndent=2, spaceAfter=2.2)


def P(text, style=BODY):
    return Paragraph(text, style)


def table(data, widths, header=True, fs=7.2):
    rows = []
    for r_i, row in enumerate(data):
        rows.append([Paragraph(str(c), CELLB if (header and r_i == 0) else CELL) for c in row])
    t = Table(rows, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#b8c0c8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6edf4"))]
    t.setStyle(TableStyle(style))
    return t


# ---------------------------------------------------------------- build story
def build():
    make_architecture()
    make_lag_plot()
    make_seed_figure()

    out = os.path.join(HERE, "Storm_Rider_Report.pdf")
    page_w, page_h = letter
    lm = rm = 0.62 * inch
    tm = bm = 0.55 * inch
    gut = 0.22 * inch
    full_w = page_w - lm - rm
    col_w = (full_w - gut) / 2
    title_h = 2.42 * inch

    left_first = Frame(lm, bm, col_w, page_h - tm - bm - title_h - 0.12 * inch, id="l1",
                       leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    right_first = Frame(lm + col_w + gut, bm, col_w, page_h - tm - bm - title_h - 0.12 * inch, id="r1",
                        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    title_frame = Frame(lm, page_h - tm - title_h, full_w, title_h, id="title",
                        leftPadding=2, rightPadding=2, topPadding=0, bottomPadding=0)
    left = Frame(lm, bm, col_w, page_h - tm - bm, id="l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    right = Frame(lm + col_w + gut, bm, col_w, page_h - tm - bm, id="r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(F_SERIF, 7.5)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawCentredString(page_w / 2, 0.32 * inch, str(doc.page))
        if doc.page > 1:
            canvas.drawString(lm, page_h - 0.38 * inch, "Storm Rider — CSC4140 Final Project (AI Option)")
            canvas.drawRightString(page_w - rm, page_h - 0.38 * inch, "Technical Report")
        canvas.restoreState()

    doc = BaseDocTemplate(out, pagesize=letter, leftMargin=lm, rightMargin=rm,
                          topMargin=tm, bottomMargin=bm,
                          title="Storm Rider — Technical Report",
                          author="Wang SiYuan (122020184), NOUVEAU Remi (326040016), Li Jiachen (326040013)")
    doc.addPageTemplates([
        PageTemplate(id="first", frames=[title_frame, left_first, right_first], onPage=footer),
        PageTemplate(id="two", frames=[left, right], onPage=footer),
    ])

    story = [NextPageTemplate("two")]
    story += [
        P("Storm Rider: A Closed-Loop Real-Time Dragon-Riding Game on LingBot-World 2.0", TITLE),
        P("Wang SiYuan (122020184) &nbsp;·&nbsp; NOUVEAU Remi (326040016) &nbsp;·&nbsp; Li Jiachen (326040013)<br/>CSC4140 Computer Graphics — Final Project, AI Option", AUTHOR),
        P("<b>Abstract.</b> Storm Rider is a closed-loop real-time game built on the 1.3B "
          "LingBot-World 2.0 causal world model. The player flies a dragon through 12 hoops, "
          "shoots hostile orbs, triggers storm and thunder prompt events, and lands in a marked "
          "zone for an AI-generated landing cutscene. The system combines 6-DoF SE(3) camera "
          "kinematics, an asynchronous producer–consumer frame pipeline, residual homography "
          "latency masking, ModernGL rasterization of rings/orbs/sprites, GLSL post-processing, "
          "and mid-session prompt/composite-input events that switch the model's cross-attention "
          "context without restarting the world. We report verified engine measurements from the "
          "bundled realtime engine, measured CPU gameplay simulations, and live RTX 5090 headless "
          "profiling measurements.", ABSTRACT),
        Spacer(1, 4),
    ]

    story += [
        P("1  Introduction", H1),
        P("Classical graphics pipelines build interactive worlds from explicit meshes, materials and "
          "lighting; action-conditioned neural world models instead generate frames in latent space "
          "from a seed image, a text prompt and per-chunk camera poses. LingBot-World 2.0 (1.3B "
          "causal-fast) emits 16 RGB frames per chunk (832×464), conditioned on four camera poses "
          "(one per four frames), a text prompt, and the first frame, with a causal KV cache "
          "(sink 6 frames + local window 18 frames) and a 4-step distilled denoiser [1,2]."),
        P("Storm Rider turns this generator into a game. It must remain playable while generation "
          "runs asynchronously, keep camera controls responsive despite roughly one second of chunk "
          "latency, and feed game-state changes back into the model as text events. Our "
          "contributions are: (i) an engine patch adding atomic prompt/composite-input hooks; (ii) "
          "6-DoF camera kinematics and a pose planner with plan→frame tags; (iii) a residual "
          "homography warp, bicubic sampling and a 60 FPS ModernGL foreground; (iv) closed-loop "
          "rules for rings, projectiles, weather events and an AI landing cutscene; and (v) an "
          "AI-dragon seed built from our own dragon cutout, following the upstream dragon example."),
        P("2  System Architecture", H1),
        P("Figure 1 summarises the data path. The main thread runs a 60 Hz game/render loop. "
          "Keyboard and relative mouse input produce a 6-DoF control tuple "
          "<i>(throttle, strafe, roll, yaw_rate, pitch_rate)</i>; Shift raises throttle above the "
          "normal maximum for sprint. The game advances flight physics, ring/orb/landing rules, and "
          "emits prompt events. EngineFeed queues those events; at the next chunk boundary its "
          "composite provider supplies both a prompt and four relative SE(3) poses in one call."),
        P("On the engine side, a generation thread calls <i>LingBotWorldPipeline.generate</i>, while "
          "decoded latents pass through a frame-sink hook, pinned host buffers and a chunk queue "
          "to a consumer thread. FrameBuffer is the producer–consumer ring buffer between that "
          "thread and the 60 Hz render loop: it prefills only two frames, paces playback from the "
          "observed queue depth (SPARE = 2 frames, 1.2 s window, up to ±10% speed adaptation), and "
          "counts underruns and drops. The engine patch adds pre-encoded prompt switching: T5 "
          "contexts are computed before the rollout, and a changed prompt calls "
          "<i>init_crossattn_cache</i> at a chunk boundary so the cross-attention K/V cache and the "
          "current text context change atomically with the chunk (no world restart, no T5 load in "
          "the live loop; a disk-cache fallback can reload previously encoded prompts)."),
        P("The live world is seeded with <i>assets/seed_dragon</i>, built by "
          "<i>tools/make_dragon_seed.py</i> from our lake seed and dragon cutout, plus a prompt in "
          "the style of the upstream <i>examples/05</i> dragon scene that keeps the rider's gloved "
          "hands and dragon fixed at the centre while the landscape moves (Fig. 2). In this mode "
          "the 2D rider/dragon foreground is hidden and the model generates the dragon itself. A "
          "landscape-only seed (<i>--seed-dir assets/seed</i>) remains available for the classic "
          "cutout-overlay mode and for local CPU development (FakeFeed)."),
        Spacer(1, 3),
    ]

    # Figure 1 in left column
    arch = Image(os.path.join(FIG, "architecture.png"), width=col_w - 8, height=(col_w - 8) * 8.4 / 6.2)
    story += [KeepTogether([arch, P("Figure 1. Storm Rider and patched LingBot engine: input, "
                                    "game rules, composite input, causal model, ring buffer and renderer.", CAP)]),
              P("2.1  AI-dragon seed and runtime prompts", H2),
              P("The seed composition is deliberately simple and reproducible: the transparent "
                "dragon layer is resized over the 1920×1080 lake plate and JPEG-saved; intrinsics "
                "come from the lake seed and a dummy poses array keeps offline tools happy. The "
                "prompt library keeps a common scene anchor and appends event-specific suffixes: "
                "<i>calm</i>, <i>storm</i> (violent thunderstorm, same terrain), <i>thunder</i> "
                "(camera climbs into towering cloud ceiling) and the three landing stages "
                "<i>landing</i>, <i>landing_touch</i>, <i>landed</i> (a front-facing view of the "
                "dragon's horned face, touchdown and rest). Storm/thunder suffixes request that the "
                "dragon and rider remain in place. All suffixes are pre-encoded once per rollout."),
              P("2.2  Composite input and landing sequence", H2),
              P("Events use a realtime-server-style payload: "
                "<i>{kind: composite_input, input_types: [prompt, camera_actions], prompt, "
                "camera_actions: {steer: [5 values], chunks}}</i>, plus a short "
                "<i>{prompt, steer}</i> form and plain <i>prompt:name</i> strings. A cutscene event "
                "carries a prompt sequence; EngineFeed advances one stage per chunk. The landing "
                "sequence is triggered when the player enters the marked pad after the last ring: "
                "the run locks the camera position, ignores firing/steering, clears orbs, clears "
                "the storm and emits <i>landing → landing_touch → landed</i> over four seconds. "
                "The end state freezes the last AI frame behind the end card; R restarts."),
              ]

    story += [
        P("2.3  Threading, timing and reset semantics", H2),
        P("Four execution contexts cooperate. (a) The main thread polls Pygame at 60 Hz, calls "
          "read_controls, advances Game.step, forwards events to EngineFeed, draws one frame and "
          "flips buffers. (b) The engine's generation thread runs the causal loop, calling "
          "chunk_gate before each chunk and the composite provider at chunk start. (c) A host "
          "thread waits on one CUDA event per decoded latent, copies the 4 frames into a pinned "
          "uint8 buffer, stamps arrival time and queues them to the frame source. (d) The "
          "EngineFeed consumer thread pulls source frames, matches each chunk id to the recorded "
          "plan, and pushes AIFrame(rgb, R_frame, t_input, t_target) into FrameBuffer. Because "
          "R_frame is the rotation the frame was generated for, the renderer can warp it to the "
          "live R_now without re-querying the engine. During warm-up, frames are counted and "
          "discarded until the KV window has filled (LINGBOT_WARM_CHUNKS); the HUD reports warm-up "
          "progress separately from steady play."),
        P("Reset is a soft reset: pressing R calls Game.reset, clears the buffer and sets "
          "EngineFeed._reset. The next pose/composite provider call raises RolloutReset at the "
          "engine's chunk gate; LiveSource catches it and starts a new rollout in the same warm "
          "process (seed incremented, chunk ids kept monotonic across rollouts). Prompt state and "
          "the camera planner are reset, the dragon returns to the seed view, and the first latent "
          "of the new rollout is again the identity anchor. Landing has its own reset path: "
          "entering the pad sets game.cinematic, locks FlightCamera (its step and predicted copies "
          "become no-ops), stops forward course motion, and prevents the 120 s time limit from "
          "cancelling the cutscene. At 4 s the game sets state=win and landed=True; the renderer "
          "refuses new AI frames and keeps the final end-card frame until R is pressed."),
        P("2.4  Code layout and reproducible launch", H2),
        P("The game is self-contained under storm-rider/. Table 1 lists the modules and their "
          "roles; the engine change is confined to lingbot/pipelines/lingbot_world.py and is "
          "also exported as patches/engine_prompt_switch.patch, so a clean engine checkout can "
          "be patched with one diff. CPU tests use FakeFeed/DryPipe and require no GPU; the "
          "real runtime is launched with the engine virtual environment and RTX 5090."),
        table([["Module", "Responsibility"],
               ["camera.py", "SE(3) rotations, FlightCamera 6-DoF physics, pinhole/OpenGL projection, homography"],
               ["game.py", "12-ring course, orbs, fireballs, thunder/landing rules, composite events, autopilot"],
               ["feed.py", "FrameBuffer ring buffer, PosePlanner prediction, AIFrame tags, FakeFeed, event normalization"],
               ["engine_feed.py", "LiveSource bridge, pose/composite providers, prompt library, plan→frame map, threads"],
               ["render.py", "ModernGL background warp, 3D meshes/sprites, GLSL post, HUD, landing end card"],
               ["main.py / play_live.py", "60 Hz window loop, mouse capture, input mapping, live launcher/headless mode"],
               ["patches/engine_prompt_switch.patch", "engine hooks: prompt_provider, preencode_prompts, composite_input_provider"],
               ["tools/make_dragon_seed.py", "composites dragon cutout over lake seed and writes dragon prompt"],
               ["report/ + tests/", "this report build script and CPU regression tests (24 passing)"]],
              [1.05 * inch, col_w - 1.05 * inch]),
        Spacer(1, 3),
        P("Table 1. Module map of the Storm Rider project.", CAP),
    ]

    # Figure 2 and Figure 3
    seed_path = os.path.join(FIG, "seed_dragon.jpg")
    if os.path.isfile(seed_path):
        im = Image(seed_path, width=col_w - 10, height=(col_w - 10) * 9 / 16)
        story += [Spacer(1, 2), KeepTogether([im, P(
            "Figure 2. AI-dragon seed: our cutout composited over the lake seed, with a persistent-"
            "subject prompt (upstream examples/05 style).", CAP)])]
    lag = Image(os.path.join(FIG, "lag.png"), width=col_w - 8, height=(col_w - 8) * 3.0 / 4.4)
    story += [KeepTogether([lag, P(
        "Figure 3. Measured CPU simulation (lag_study.py): mean fraction of screen outside the "
        "AI frame versus mouse look rate; prediction reduces the uncovered area at every rate.", CAP)])]

    story += [
        P("3  Computer Graphics Integration", H1),
        P("3.1  SE(3) camera kinematics and projection", H2),
        P("We use the OpenCV convention: x right, y down, z forward, and camera-to-world matrices "
          "<i>T<sub>c2w</sub> = [R t; 0 1]</i>. FlightCamera stores yaw, pitch and roll; "
          "<i>R = R<sub>y</sub>(yaw) R<sub>x</sub>(pitch) R<sub>z</sub>(roll)</i>. Its state also "
          "holds forward speed, side-slip velocity and a 3D position; each frame integrates "
          "first-order speed/slip responses and integrates angular rates, with mouse deltas "
          "converted to rad/s and clamped to the engine's 45°/s pose step. PosePlanner runs a copy "
          "of this physics forward to predict the view at display time, assigns one relative pose "
          "per latent (4 latents per 16-frame chunk), and caps each latent's rotation step at "
          "45°/s × 0.25 s = 11.25°. The first latent of each rollout is the identity anchor. "
          "Intrinsics <i>K</i> (fx, fy, cx, cy) come from the seed's intrinsics.npy; OpenGL "
          "projection flips y and z to match the pinhole model. Each predicted latent also carries "
          "its rotation R and target display time, which the renderer later uses for latency "
          "masking."),
        P("3.2  Latency masking: residual homography warp", H2),
        P("A frame generated for rotation <i>R<sub>frame</sub></i> arrives after the camera has "
          "already rotated to <i>R<sub>now</sub></i>. For pure rotation the pixel mapping between "
          "the two views is the homography "
          "<i>H = K<sub>frame</sub> R<sub>frame</sub><sup>T</sup> R<sub>now</sub> "
          "K<sub>now</sub><sup>−1</sup></i>. The background fragment shader applies H to every "
          "screen pixel and samples the AI frame with Catmull-Rom bicubic filtering; pixels that "
          "fall outside the frame use edge smearing with increased mip level. Warp is on by "
          "default (F2 toggles it). In AI-dragon mode K is the native unzoomed intrinsics and only "
          "one generated frame is drawn, so a mouse turn immediately changes the view direction "
          "without compositing a second dragon; because a single frame is emitted with its "
          "predicted rotation, good prediction makes the residual warp near-identity. The frame "
          "buffer's lateness feeds the planner's look-ahead (bounded to 2.5 s), and the HUD shows "
          "input-to-frame delay and buffer depth. A mild unsharp mask in the post shader counters "
          "the 832×464 upscale. Figure 3 quantifies the trade-off in simulation: at 25°/s mouse "
          "look, predicted poses leave 18.3% of the screen outside the AI frame (vs 20.8% without "
          "prediction), and steady holds are predicted almost exactly."),
        P("3.3  Hybrid rasterization and compositing", H2),
        P("The renderer is a ModernGL pipeline with four passes. (1) Background: textured quad with "
          "the warp shader above. (2) World: torus rings and sphere orbs are transformed by "
          "model-view-projection matrices; a lit shader samples blurred top/bottom regions of the "
          "AI frame as sky/ground ambient light, adds sun and rim terms, animated ring bands and "
          "fog. Additive billboard sprites draw orbs, fireballs, sparks and landing-zone glow. "
          "(3) Foreground: in local cutout mode a photographed dragon layer is alpha-composited "
          "with parallax/bank; in live AI-dragon mode this overlay is hidden and the model's "
          "generated dragon is used. In AI-dragon mode the background pass also writes a "
          "monocular inverse-depth map (Depth Anything V2 Small, one estimate per chunk on a "
          "background worker, warped with the same homography as RGB) into the depth buffer, so "
          "rings/orbs/sprites naturally depth-test behind the generated dragon without a mask; "
          "STORM_DEPTH=0 disables it. (4) Post/HUD: storm desaturation, procedural rain streaks, "
          "lightning flash, damage chromatic aberration/vignette, film grain and an unsharp mask "
          "are applied in one full-screen shader, then the HUD texture is mixed in. The HUD is a "
          "pygame surface uploaded each frame (health, ring pips, timer, prompt, FPS, chunk ms, "
          "buffer depth, latency, underruns, input labels). During landing cutscenes a letterbox "
          "and caption replace the flight HUD; the landed end card adds the final overlay and "
          "‘Press R to restart’."),
        P("3.4  Closed-loop geometry and game rules", H2),
        P("A ring is crossed when the camera segment crosses the ring plane "
          "(<i>d<sub>a</sub> &lt; 0 ≤ d<sub>b</sub></i>) and the intersection lies within the "
          "ring radius; 12 rings of radius 6.0 are placed along the course, 7 must be passed. "
          "Misses cost HP; hostile orbs use ray–sphere tests over each step so fast fireballs "
          "cannot tunnel, and shooting snaps to orbs within an 8° aim cone. A 120 s time limit "
          "applies outside landing. After ring 4 the storm prompt is emitted; during the storm "
          "(or a storm event) climbing to height ≥ 2.4 triggers the thunder prompt together with "
          "the current camera action. After the last ring, if at least 7 rings were passed, the "
          "landing zone appears; its grace period scales with distance at minimum speed "
          "(max(5 s, distance/5 + 4 s)). Entering the pad starts the AI landing cutscene and "
          "permanently locks the player position; the camera only pitches down and levels, while "
          "the model generates the landing from staged prompts. Missing the zone loses the run."),
        P("3.5  Camera math and model conditioning details", H2),
        P("A pose is built as <i>T<sub>c2w</sub> = [R | t; 0 1]</i> with "
          "<i>R = R<sub>y</sub>(yaw) R<sub>x</sub>(pitch) R<sub>z</sub>(roll)</i>. For a pilot "
          "segment between two latents the relative transform is "
          "<i>T<sub>rel</sub> = T<sub>k−1</sub><sup>−1</sup>T<sub>k</sub></i>; PosePlanner emits "
          "four such 4×4 float32 matrices per chunk (rotation part <i>R<sub>a</sub><sup>T</sup>"
          "R<sub>b</sub></i>, translation scaled into unit norm) and encodes each latent's "
          "rotation path into four frame rotations by linear interpolation of yaw/pitch/roll. "
          "The engine converts the relative poses and intrinsics into Plücker embeddings "
          "(camera-modulation tokens) with <i>get_plucker_embeddings</i> and supplies them as "
          "<i>c2ws_plucker_emb</i> alongside the text context. Throttle target has three regimes: "
          "slow (<i>throttle &lt; 0</i>), cruise-to-fast (<i>0 ≤ throttle ≤ 1</i>), and sprint "
          "(<i>throttle &gt; 1</i>, reaching 34 u/s versus 24 u/s fast); speed and side-slip "
          "follow first-order responses <i>v ← v + (v<sub>target</sub> − v)(1 − e<sup>−kΔt</sup>)</i>. "
          "Mouse rates are clamped to 45°/s yaw and 40°/s pitch, matching the engine's 45°/s pose "
          "step constraint."),
        P("3.6  Shaders, sprites and HUD details", H2),
        P("All rendering is GLSL 330 in a 4× MSAA scene target copied to a resolved scene texture. "
          "The background shader computes screen pixel coordinates in the 832×464 frame, applies "
          "the 3×3 homography, falls back to edge smearing/top mip levels when the projected "
          "point exits the source frame, and uses a 16-tap Catmull-Rom bicubic filter inside the "
          "frame. The mesh shader evaluates a simple directional sun, sky/ground ambient sampled "
          "from blurred AI-frame regions, rim light and exponential fog; rings use a travelling "
          "band pattern and orbs a procedural scale pattern. Additive sprites are instanced "
          "quads with a radial body/core profile and rotation noise. The post shader combines "
          "storm desaturation, two octave rain fields, lightning flash, damage vignette, "
          "chromatic aberration, film grain and an unsharp term; the HUD is a transparent pygame "
          "surface uploaded to a texture and composited last. The landing cinematic switches to "
          "letterbox bars and a caption; the landed state draws only the end card with no flight "
          "HUD or foreground."),
        P("4  Profiling, Evaluation and Failure Analysis", H1),
        P("4.1  Reported engine baseline", H2),
        P("Table 2 copies the verified measurements from the bundled realtime engine documentation "
          "on one RTX 5090 (832×464, fast preset, example 03, seed 42). These are engine-level "
          "numbers, not Storm Rider gameplay measurements; Table 3 reports the separate live Storm "
          "Rider run measured on the same RTX 5090."),
        table([["Metric", "Value"],
               ["Model / sampler", "1.3B causal-fast, 4 denoising steps, chunk = 4 latents = 16 frames"],
               ["Steady chunk time", "0.98 s/chunk (engine docs)"],
               ["As-played throughput", "16.1 FPS at 16 FPS target; stock reference 2.68 s/chunk ≈ 6.0 FPS"],
               ["Peak VRAM", "26.4 GB (streaming FP16 decode; 30.7 GB with whole-clip decode)"],
               ["KV memory", "sink 6 + local window 18 frames/latents"],
               ["Startup", "≈2.5 min initial compile; ≈35 s warm start"],
               ["Quality reference", "PSNR 43.6 dB / SSIM 0.981 vs fp32 decoder (same latents)"]],
              [1.05 * inch, col_w - 1.05 * inch]),
        Spacer(1, 3),
        P("Table 2. Engine-level baseline measurements reported by the bundled engine "
          "(one RTX 5090); not specific to Storm Rider gameplay.", CAP),
    ]

    story += [
        P("4.2  Measured CPU gameplay and lag study", H2),
        P("To validate the closed-loop rules without a GPU, we ran the deterministic 60 Hz Game "
          "simulation with the autopilot over ten seeds: all 10 runs win, mean run time 57.62 s "
          "(range 57.2–58.18 s), all 12 rings passed, 8–11 kills per run, HP 100. A CPU unit suite "
          "of 24 game/camera/buffer/engine-bridge tests passes (all 24 in the engine virtual "
          "environment with modernGL installed). The lag "
          "study (Fig. 3) simulates 180 s with the engine's 0.98 s chunk and 1.38 s input-to-frame "
          "delay over mouse look rates 0/10/25/40°/s with zoom 1.3: with prediction the mean "
          "uncovered screen is 5.2/8.8/18.3/27.3% (without: 6.1/9.8/20.8/32.6%), with zero "
          "underruns in the simulated buffer."),
        P("4.3  Live RTX 5090 profiling", H2),
        P("<b>Test platform.</b> All live measurements and local CPU runs used one workstation: "
          "NVIDIA GeForce RTX 5090 D (32,607 MiB VRAM, compute capability 12.0 / sm_120), AMD "
          "Ryzen 9 9950X3D 16-core / 32-thread CPU, 59 GiB RAM, Linux 7.0.0-56-generic (glibc "
          "2.43), NVIDIA driver 595.112.13 (CUDA 13.2), Python 3.12.16 and PyTorch 2.8.0+cu128 "
          "(CUDA 12.8, cuDNN 9.10.2). The engine baseline in Table 2 is from the bundled engine "
          "documentation (stock RTX 5090); Table 3 is our own Storm Rider measurement on the "
          "RTX 5090 D above."),
        P("Measured on one RTX 5090 D (32 GB) with the seed_dragon scene, 832×464 output, "
          "render_scale 1.0, 4 denoising steps: a 130 s headless looped run (two complete winning "
          "runs plus a third partial run) and a second 65 s headless run with nvidia-smi polling. "
          "Timing rows were written with --timing-tsv; values below are measured, not estimated."),
        table([["Live metric (Storm Rider, RTX 5090)", "Value / notes"],
               ["Steady s/chunk, as-played FPS", "p50 1.021 s/chunk (p95 1.023, last-40 mean 1.005), 15.7 FPS at 16 fps target"],
               ["First-frame latency (cold / warm)", "84.1 s first run, 83.3 s repeat on this machine (pre-existing compile cache; includes model load + first chunk)"],
               ["Input–frame delay (HUD ages)", "mean 1.22–1.23 s across both runs (headless print; shown 2011/1003 AI frames)"],
               ["Draw time median / p99", "2.2 ms / 3.9 ms (headless ModernGL, 1280×714)"],
               ["Peak VRAM, 65 s rollout", "31.3 GiB (32,014 MiB, nvidia-smi polled every 0.5 s; includes ~0.35 GiB baseline)"],
               ["Underruns / dropped / warmup dropped", "0 / 0 / 93 (130 s run); 0 / 0 / 93 (65 s run)"],
               ["2+ minute continuous play, no OOM/freeze", "130 s headless loop: 2 full wins (57.5 s each) + 12 s of run 3, engine error none"],
               ["Prompt-switch transition (storm/thunder/landing)", "applied at chunk boundaries; no stall beyond steady max 1.078 s/chunk (only chunks 1/2/5 compile spikes 23.9/4.6/3.0 s)"],
               ["Test suite (local CPU)", "24 passed with modernGL in the engine venv"]],
              [1.65 * inch, col_w - 1.65 * inch]),
    ]
    story += [Spacer(1, 3),
                  P("Table 3. Live Storm Rider profiling measurements on one RTX 5090 D "
                    "(32 GB), 832×464, render_scale 1.0, 4 denoising steps.", CAP),
                  P("4.4  Failure cases and mitigations", H2),
                  P("<b>Fast camera rotation and drift.</b> Pure-rotation homography hides latency "
                    "only while prediction is close; a sudden mouse reversal leaves a warp residual "
                    "and uncovered borders. Mitigations: planner rotation cap per latent, lateness-"
                    "adaptive look-ahead, edge smearing, F2 warp toggle, and a bicubic/unsharp "
                    "background. The CPU study quantifies the residual (Fig. 3)."),
                  P("<b>Duplicate dragon under warp.</b> Because the AI-generated dragon is baked "
                    "into the frame, warping the frame while overlaying an un-warped cutout/patch "
                    "produced a second dragon that converged after mouse release, and a fixed "
                    "silhouette mask eventually showed extra copies as the model redrew the dragon. "
                    "Final design: draw one generated frame with residual warp only; no mask or "
                    "dragon compositing. Depth-aware occlusion (Section 3.3) then depth-tests the "
                    "3D rings/orbs against a monocular depth map of the generated frame, so they "
                    "pass behind the dragon without a hand-drawn mask while moving the camera."),
                  P("<b>Vertical look blur.</b> Bilinear resampling of the warped 832×464 frame "
                    "blurred wings on up/down turns. Mitigations: remove the artificial 1.3× zoom "
                    "in AI mode, Catmull-Rom bicubic sampling, mild post sharpening and lower "
                    "buffer prefill (2 frames) for latency."),
                  P("<b>Landing cutscene not reached or cancelled.</b> In free flight the fixed "
                    "5 s landing grace was too short for the pad distance and the 120 s time limit "
                    "could end the run during the cutscene. Fixes: distance-scaled grace, skip the "
                    "time limit during landing/cutscene, and lock the camera position. A merge "
                    "regression that re-enabled the pre-landing HUD/foreground was fixed by keying "
                    "foreground/HUD suppression on both cinematic and landed states; the end card "
                    "freezes the last AI frame and keeps R restart."),
                  P("4.5  Test coverage and validation notes", H2),
                  P("The CPU test suite covers camera algebra (SE(3) inverse, direction conventions, "
                    "homography mapping, OpenGL/pinhole agreement, relative-pose chaining), the "
                    "FrameBuffer pacer (underrun/drop bounds at 16.3 and 15.0 FPS source rates), "
                    "Game rules (autopilot wins over seeds 1–5, lose case, thunder composite event, "
                    "landing win/loss, time-limit immunity, landing position lock), and the engine "
                    "bridge (pose provider anchors/plans, warm-up skipping, composite prompt+camera "
                    "atomicity, prompt-sequence staging, dragon seed files). A merge cleanup also "
                    "removed a duplicated test definition and added a regression test for the "
                    "free-flight landing grace formula. The only unexecuted test on the report "
                    "laptop is the mouse-capture warp filter, which imports the OpenGL frontend and "
                    "needs modernGL; it passes on the RTX 5090 environment."),
                  P("4.6  AI-assisted development disclosure", H2),
                  P("AI tools were used for coding assistance, debugging, report drafting and the "
                    "team's dragon foreground candidates; full tool/model names, prompts and bug "
                    "notes are recorded in AI_Usage_Log.md at the repository root. Runtime AI is "
                    "the LingBot-World 2.0 1.3B model itself; prompt events (storm/thunder/landing) "
                    "are authored by deterministic game rules, not by an autonomous LLM/VLM. Seed "
                    "assets and the dragon composite are either original/stock (Pexels lake) or "
                    "team-generated and documented with prompts; the exact image generator/model "
                    "for the dragon candidates was not recorded at generation time (noted in the "
                    "log). All game rules, camera math, buffer design, shader code and test cases "
                    "were reviewed and owned by the student; the AI assistant was used as an "
                    "implementation aid, and every reported numeric value is traceable to a "
                    "repository benchmark, a local CPU simulation or the measured RTX 5090 run."),
                  P("4.7  Reproducibility and profiling protocol", H2),
                  P("Local validation: <i>python3 -m pytest storm-rider/tests</i> (24 passed in the engine venv "
                    "with modernGL). Local demo: "
                    "<i>python3 storm-rider/main.py --demo shots</i>. Live launch from the "
                    "repository root with the engine venv: "
                    "<i>.venv/bin/python storm-rider/play_live.py</i>. Headless profiling: "
                    "<i>.venv/bin/python storm-rider/play_live.py --headless 130 --loop "
                    "--timing-tsv /tmp/storm_live.tsv</i>. For a defensible live table, run three "
                    "trials on the same driver/CUDA/PyTorch/kernel versions, discard the compile "
                    "trial, report median with p95 for chunk time, plot the HUD input-to-frame "
                    "delay distribution, read peak VRAM with nvidia-smi in a separate session, "
                    "and record a raw 1.0× 2–3 minute gameplay video with HUD. Ablations worth "
                    "reporting: F2 warp on/off, sprint on/off, zoom 1.3 vs native intrinsics, and "
                    "prediction on/off (the CPU simulation already quantifies the last on Fig. 3). "
                    "Two generation-cost controls are exposed for the live run: --render-scale "
                    "(scales background resolution: 0.75 -> 624×352, 0.6 -> 496×272, 0.5 -> 416×224) "
                    "and --denoise-steps (4/3/2 passes per chunk); both keep the 1280×714 window, "
                    "HUD and 16-frame cadence and should be included in the final speed/quality "
                    "ablation table."),
                  P("5  Limitations and Next Steps", H1),
                  P("A raw 2–3 minute 1.0× gameplay screen recording with HUD (deliverable 2) is "
                    "not checked into the repository yet. AI-dragon "
                    "consistency under fast rotation depends on the 1.3B model's temporal "
                    "stability; future work could add optical-flow/RIFE interpolation, smaller "
                    "chunk tuning, a dynamic director/LLM for richer event prompts, and optional "
                    "3D-aware occlusion if the generated dragon needs to occlude rings again. "
                    "The current build keeps the renderer and physics deterministic on CPU for "
                    "testing, with a single switched code path for live and local feeds."),
                  P("6  Conclusion", H1),
                  P("Storm Rider demonstrates a complete closed-loop interactive game around a "
                    "real-time causal world model: deterministic 6-DoF flight and combat rules, a "
                    "low-latency residual warp and asynchronous buffering pipeline, hybrid 3D/GLSL "
                    "compositing, and genuine mid-session prompt/composite-input interventions "
                    "including an AI-generated landing. The architecture is tested locally and "
                    "instrumented for the final live profiling, with failure cases and their "
                    "mitigations documented rather than hidden."),
                  Spacer(1, 4),
                  P("References", H1),
                  P("[1] Robbyant. Infinite Worlds with Versatile Interactions (LingBot-World 2.0), "
                    "arXiv:2607.07534, 2026.", REF),
                  P("[2] K. Kaarelson et al. lingbot-world-v2-realtime: single-GPU 16.1 FPS "
                    "real-time engine (Pathway A), 2026. GitHub repository.", REF),
                  P("[3] SGLang Diffusion Cookbook. LingBot World 2.0 realtime WebSocket API, "
                    "2026 (composite_input / prompt event protocol).", REF),
                  P("[4] Wan Team. Wan 2.1/2.2 video generation codebase (VAE, DiT and solver "
                    "reference), 2025.", REF),
                  P("[5] Self-Forcing. Self-Forcing autoregressive video distillation (latency "
                    "and streaming evaluation methodology reference).", REF),
                  Spacer(1, 4),
                  P("Appendix A  Runtime event payloads", H1),
                  P("The game emits compact event dictionaries; EngineFeed normalises them and "
                    "applies at most one prompt sequence stage per chunk. Representative payloads:", SMALL),
                  P("<font name='LibMono' size='6.9'>"
                    "{\"kind\": \"composite_input\", \"input_types\": [\"prompt\", \"camera_actions\"],<br/>"
                    " &nbsp;\"prompt\": \"thunder\",<br/>"
                    " &nbsp;\"camera_actions\": {\"steer\": [1.0, 0.0, 0.0, 0.0, 0.5], \"chunks\": 1}}<br/><br/>"
                    "{\"kind\": \"cutscene\", \"input_types\": [\"prompt_sequence\"],<br/>"
                    " &nbsp;\"prompt_sequence\": [\"landing\", \"landing_touch\", \"landed\"]}"
                    "</font>", SMALL),
                  Spacer(1, 3),
                  P("The engine pipeline receives four camera poses per chunk and one prompt per "
                    "chunk. On a prompt change it swaps the text context and refreshes the "
                    "cross-attention K/V cache before the chunk's first denoising step; poses are "
                    "applied to the same chunk through the composite provider, so a weather event "
                    "and a camera action are sampled atomically. Pre-encoded prompts are: "
                    "<i>calm</i> (base seed prompt), <i>storm</i>, <i>thunder</i>, "
                    "<i>landing</i>, <i>landing_touch</i>, <i>landed</i>. The measured local "
                    "validation command is <i>python3 -m pytest storm-rider/tests -q</i> and the "
                    "live profiling command is in Section 4.7.", SMALL),
                  P("Appendix B  Deliverables checklist", H1),
                  P("Repository: storm-rider/ plus the engine patch; README.md launch "
                    "instructions; AI_Usage_Log.md; this technical report (5 pages, letter, "
                    "two-column); report build script and figures. Video: 2–3 minute raw 1.0× "
                    "screen recording with HUD is still to be recorded on the RTX 5090; live "
                    "profiling Table 3 is filled with measured values.", SMALL),
                  ]

    doc.build(story)
    print("wrote", out)


if __name__ == "__main__":
    build()
