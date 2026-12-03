#!/usr/bin/env python
"""Animated results for the project video (52 s; the safety-check scene is video_clips.py safety, 1080p). FFMPEG=<binary> python scripts/video_results.py
Scene 1 (0-20 s): 214 dots per method, one per test scene, coloured by outcome (paper Table I).
Scene 2 (20-41 s): success on the 80 held-out scenes as planning time is scaled (docs/report/data/compute_sweep_summary.csv).
Scene 3 (41-52 s): success as motion predictions get worse (docs/report/data/sweep_summary.csv)."""
import os, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.animation import FFMpegWriter
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "docs/video/shivam"; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "font.size": 22,
                     "animation.ffmpeg_path": os.environ.get("FFMPEG", "ffmpeg")})
BOLD = dict(family="cmb10")
OUTC = [("success", "#2a7f62"), ("collision", "#cf4436"), ("ran out of time", "#b4b8bf"), ("dropped", "#e3a52f")]
M = [("Reactive QP", (132, 6, 71, 5), "2 ms"), ("Space-time RRT", (173, 0, 41, 0), "0.9 s per plan"),
     ("Trajectory opt.", (195, 9, 10, 0), "1.5 s per plan"), ("PPO", (193, 17, 1, 3), "1 ms")]
DOTS = M[:3] + [("BC", (151, 58, 2, 3), "1 ms"), ("BC + DAgger", (155, 57, 2, 0), "1 ms"), ("PPO", (193, 17, 1, 3), "1 ms")]
START = [0.6, 0.6, 0.6, 10.5, 12.0, 14.5]  # when each column fills (spoken order)
COL = ["#d9822b", "#2f6fb0", "#2a7f62", "#b5362c"]
TAG = ["(A) reactive QP", "(B) space-time RRT", "(C) trajectory opt.", "(D) PPO policy"]
d = pd.read_csv(ROOT / "docs/report/data/sweep_summary.csv")
sweep = lambda q: {t: d[(d.controller == t) & q].copy() for t in TAG}
ease = lambda x: (lambda x: x * x * (3 - 2 * x))(float(np.clip(x, 0, 1)))
fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
rng = np.random.default_rng(0); ORDER = [rng.permutation(214) for _ in range(6)]

def title(s, sub=""):
    fig.text(0.05, 0.915, s, fontsize=46, **BOLD); fig.text(0.05, 0.858, sub, fontsize=25, color="#555")

def dots(t):
    title("How did each method do?", "Each dot is one of our 214 test scenes (at least 209 are possible)")
    for i, (n, v, c) in enumerate(DOTS):
        x0 = 0.04 + 0.156 * i; x = x0 + 0.07
        ax = fig.add_axes([x0, 0.27, 0.14, 0.47]); ax.axis("off"); ax.set_aspect("equal")
        lab = np.repeat(np.arange(4), v); assert len(lab) == 214
        col = np.array([OUTC[k][1] for k in lab], object)
        xy = np.array([(j % 11, -(j // 11)) for j in range(214)], float)
        k = int(214 * ease((t - START[i]) / (4.5 if i < 3 else 2.5))); shown = np.full(214, "#eceef0", object); sel = ORDER[i][:k]; shown[sel] = col[sel]
        ax.scatter(xy[:, 0], xy[:, 1], s=255, c=list(shown), linewidths=0); ax.set_xlim(-0.7, 10.7); ax.set_ylim(-19.7, 0.7)
        fig.text(x, 0.765, n, ha="center", fontsize=25, **BOLD)
        if k: fig.text(x, 0.185, f"{100 * v[0] / 214 * k / 214:.0f}%", ha="center", fontsize=52, color=OUTC[0][1], **BOLD)
        if c and t > START[i] + (5 if i < 3 else 2.5): fig.text(x, 0.14, "thinks for " + c.replace(" per plan", ""), ha="center", fontsize=21, color="#555", alpha=ease(t - START[i] - (5 if i < 3 else 2.5)))
    fig.add_artist(plt.Line2D([0.508, 0.958], [0.815, 0.815], color="#999", lw=2)); fig.text(0.733, 0.828, "neural network", ha="center", fontsize=22, color="#555")
    for j, (o, c) in enumerate(OUTC):
        fig.text(0.2 + 0.16 * j, 0.045, "●", color=c, fontsize=34, family="DejaVu Sans", va="center"); fig.text(0.222 + 0.16 * j, 0.045, o, fontsize=25, va="center")

def curves(t, data, x, pos, ticks, xlabel, ti, sub, note, tn, dur=5.0):
    title(ti, sub); ax = fig.add_axes([0.09, 0.195, 0.66, 0.615]); p = ease(t / dur)
    for tag, (n, *_), c in zip(TAG, M, COL):
        g = data[tag].sort_values(x); X = np.array([pos(v) for v in g[x]]); Y = 100 * g.success.values / 80; S = 100 * g.success_sd.values / 80
        xe = X[0] + p * (X[-1] - X[0]); xs = np.append(X[X < xe], xe); f = lambda A: np.interp(xs, X, A)
        ax.fill_between(xs, f(Y - S), f(Y + S), color=c, alpha=0.15, lw=0); ax.plot(xs, f(Y), color=c, lw=6, solid_capstyle="round")
        ax.scatter(X[X <= xe + 1e-9], Y[X <= xe + 1e-9], s=120, color=c, zorder=3); ax.scatter([xe], [f(Y)[-1]], s=220, color=c, zorder=4)
    if p > 0.97:
        ends = sorted((100 * data[tag].sort_values(x).success.values[-1] / 80, n, c) for tag, (n, *_), c in zip(TAG, M, COL)); y0 = -99
        for y, n, c in ends:
            y0 = max(y, y0 + 7); ax.text(max(pos(v) for v in ticks) * 1.0 + 0.12, y0, n, color=c, fontsize=29, va="center", clip_on=False, **BOLD)
    ax.set_xticks([pos(v) for v in ticks], list(ticks.values())); ax.set_ylim(0, 100); ax.set_xlim(-0.12, max(pos(v) for v in ticks) + 0.06)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"]); ax.set_ylabel("scenes solved", fontsize=26); ax.set_xlabel(xlabel, fontsize=26)
    ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
    ax.tick_params(axis="x", pad=14)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if t > tn: fig.text(0.05, 0.025, note, fontsize=31, color="#222", alpha=ease(t - tn), **BOLD)

KT = {0: "no delay", .5: "0.5x", 1: "1x", 2: "2x", 4: "4x", 8: "8x"}; ET = {0: "perfect", .02: "2%", .05: "5%", .1: "10%", .2: "20%", .4: "40%"}
kp, ep = (lambda v: float(list(KT).index(v))), (lambda v: float(list(ET).index(round(v, 3))))
END = [("Conclusions", "#2a7f62", 0, ["Trajectory opt. solved 91%\nof scenes, PPO 90%", "At 8x thinking delay:\nPPO 76%, trajectory opt. 3%", "PPO collided in 17 scenes,\ntrajectory opt. in 9"]),
       ("Limitations", "#b5362c", 10.5, ["PPO: one training seed", "All methods: given exact\nobject and obstacle motion", "Sim-to-real gap"]),
       ("Future Directions", "#2f6fb0", 20.5, ["More training seeds, for\nstatistical power", "Estimate motion\nfrom cameras", "Combine methods: plan if\nthere is time, else use PPO"])]
def end(t):
    for i, (h, c, t0, items) in enumerate(END):
        a0 = ease((t - t0) / 0.6); x = 0.045 + 0.32 * i; y = 0.64
        fig.text(x, 0.80, h, fontsize=44, color=c, alpha=a0, **BOLD)
        fig.add_artist(plt.Line2D([x, x + 0.275 * a0], [0.765, 0.765], color=c, lw=4))
        for j, it in enumerate(items):
            fig.text(x, y + 0.03, it, fontsize=31, va="top", linespacing=1.4, alpha=ease((t - t0 - 0.6 - (3.2 if i == 0 else 2.2) * j) / 0.6)); y -= 0.17

A, B = sweep(d.eps == 0), sweep(d.k == 1)
S = [(20, dots), (21, lambda t: curves(t, A, "k", kp, KT, "how long thinking takes, compared with our computer", "What if the computer were slower?", "80 held-out scenes, 10 repeats each",
      "From 4x on, PPO and the reactive QP solve the most scenes", 13, 12.0)),
     (11, lambda t: curves(t, B, "eps", ep, ET, "error in the robot's speed guesses", "What if the robot guessed speeds wrong?", "The same 80 scenes, 10 repeats each",
      "A 5% error already removes about a quarter of the planners' successes", 5.5))]
fps = int(os.environ.get("FPS", 30))
if sys.argv[1:] == ["end"]: S, name = [(30, end)], "conclusions_final"; sys.argv = sys.argv[:1]
else: name = "5abc_graphs"
if sys.argv[1:] == ["endpreview"]: end(30); fig.savefig(OUT / "preview_end.png"); sys.exit()
if len(sys.argv) > 1:  # previews: T1 T2 ...
    for T in map(float, sys.argv[1:]):
        fig.clf(); t = T
        for L, f in S:
            if t < L: f(t); break
            t -= L
        fig.savefig(OUT / f"preview_{T:g}.png")
else:
    w = FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"])
    with w.saving(fig, str(OUT / f"{name}.mp4"), 100):
        for n, (L, f) in enumerate(S):
            for i in range(int(L * fps)): fig.clf(); f(i / fps); w.grab_frame()
