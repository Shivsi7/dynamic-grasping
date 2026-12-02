#!/usr/bin/env python
"""Clean 1080p clips for the project video (headless). FFMPEG=<binary> python scripts/video_clips.py [env blocker grader time]
Each clip is a real run of the harness; stamps come from the episode monitor. Writes docs/video/shivam/*.mp4."""
import io, os, sys, subprocess
from pathlib import Path
os.environ.setdefault("HEADLESS", "1")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
import matplotlib, numpy as np
from PIL import Image, ImageDraw, ImageFont
from dyngrasp import scenario as S
from dyngrasp.baselines import NaiveInterceptController
from dyngrasp.harness import advance, build_episode
from dyngrasp.hybrid import HybridController
from dyngrasp.reactive import ReactiveQPController
from dyngrasp.rl.controller import RLController
from dyngrasp.scene import look_at_camera

OUT = ROOT / "docs/video/shivam"; OUT.mkdir(parents=True, exist_ok=True)
FF = os.environ.get("FFMPEG", "ffmpeg"); FPS = 30
TTF = Path(matplotlib.get_data_path()) / "fonts/ttf"
F = lambda n, bold=False: ImageFont.truetype(str(TTF / ("cmb10.ttf" if bold else "cmr10.ttf")), n)  # as Victor's slides
GREEN, RED = (30, 122, 92), (196, 60, 46)

def episode(spec, ctrl, view, size, latency="measured", t_end=None, stop=lambda m, t: False, tail=1.5):
    """[(t, image, state)] at FPS; state is what the monitor knows at t."""
    cam = look_at_camera("cam", *view, size[0], size[1], 46.0)
    h = build_episode(spec, ctrl, cameras={"cam": cam}, stop_on_collision=False, latency=latency)
    h.simulator.Initialize(); sc = h.scene.station.GetMyContextFromRoot(h.simulator.get_context()); m = h.monitor
    out, t_stop = [], t_end or spec.duration
    try:
        for t in np.arange(0, spec.duration + 1e-9, 1 / FPS):
            if t > t_stop: break
            m.done = False; advance(h, t)
            if t_end is None and stop(m, t) : t_stop = min(t_stop, t + tail)
            im = Image.fromarray(np.array(h.scene.station.GetOutputPort("cam.rgb_image").Eval(sc).data)[:, :, :3].copy())
            b = io.BytesIO(); im.save(b, 'JPEG', quality=96); im = b  # (frames are kept compressed: memory)
            out.append((t, im, dict(ok=m.t_success, hit=m.collisions[0].t if m.collisions else None,
                                    other=m.collisions[0].other_body if m.collisions else "", held=m.held_at_end)))
    finally:
        ctrl.close()
    print(spec.name, ctrl.name, latency, {k: out[-1][2][k] for k in out[-1][2]}, "frames", len(out), flush=True)
    return out

def pill(im, text, color, xy, n=44, anchor="mm"):
    d = ImageDraw.Draw(im); f = F(n, True); b = d.textbbox(xy, text, font=f, anchor=anchor)
    d.rounded_rectangle((b[0] - 24, b[1] - 16, b[2] + 24, b[3] + 16), 16, fill=color); d.text(xy, text, font=f, fill="white", anchor=anchor)

def head(im, text):
    d = ImageDraw.Draw(im); f = F(42, True); b = d.textbbox((im.width // 2, 56), text, font=f, anchor="mm")
    d.rounded_rectangle((b[0] - 26, b[1] - 16, b[2] + 26, b[3] + 16), 14, fill=(255, 255, 255)); d.text((im.width // 2, 56), text, font=f, fill="black", anchor="mm")

def write(name, frames, hold=1.5):
    p = subprocess.Popen([FF, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(FPS),
                          "-i", "-", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(OUT / f"{name}.mp4")], stdin=subprocess.PIPE)
    n = 0
    for im in frames: p.stdin.write(im.tobytes()); n += 1
    for _ in range(int(hold * FPS)): p.stdin.write(im.tobytes())
    p.stdin.close(); assert p.wait() == 0; print("wrote", name, n / FPS + hold, "s", flush=True)

def pair(a, b, la, lb, stamp):
    for i in range(max(len(a), len(b))):
        im = Image.new("RGB", (1920, 1080), "white")
        for x, ep, l in ((0, a, la), (964, b, lb)):
            t, f, s = ep[min(i, len(ep) - 1)]; f = Image.open(f).convert('RGB'); head(f, l)
            st = stamp(s, x > 0, t)
            if st: pill(f, *st, (f.width // 2, 990))
            im.paste(f, (x, 0))
        yield im

HELD = {s.name: s for s in S.load_scenario_set("scenarios/heldout_mixed_s5000.yaml")}
WIDE = ([1.75, -1.35, 1.2], [0.4, -0.1, 0.35]); HALF = (956, 1080)

def env():
    ep = episode(HELD["mix_0074"], RLController("results/policies/ppo_b1300"), WIDE, (1920, 1080), stop=lambda m, t: m.t_success is not None, tail=2.0)
    write("1_environment", (Image.open(im).convert('RGB') for _, im, _ in ep), 0.5)

def blocker():
    v = ([1.5, -1.25, 1.1], [0.4, 0.05, 0.35]); now = S.tall_blocker(0.1, 0.2); late = S.tall_blocker(0.1, 0.2, t_cross=now.cart.t_closest)
    a = episode(late, NaiveInterceptController(), v, HALF, stop=lambda m, t: m.t_success is not None, tail=1.0)
    b = episode(now, NaiveInterceptController(), v, HALF, stop=lambda m, t: bool(m.collisions), tail=1.5)
    write("2_blocker_timing", pair(a, b, "First version: blocker too late", "Final: blocks the grasp",
          lambda s, right, t: ("COLLISION", RED) if right and s["hit"] else (("GRASPED, NO DODGING NEEDED", GREEN) if not right and s["ok"] else None)))

def grader():
    ep = episode(HELD["mix_0043"], ReactiveQPController(), WIDE, (1920, 1080))
    write("3_grader", _grader(ep))

def _grader(ep):
    for t, im, s in ep:
        if t < 3.2: continue
        im = Image.open(im).convert('RGB')
        if s["ok"]: pill(im, "First grader: SUCCESS", GREEN, (560, 1000), 48)
        if s["ok"] and not s["held"]: pill(im, "Final grader: DROPPED", RED, (1360, 1000), 48)
        yield im

def time():
    spec = next(s for s in S.load_scenario_set("scenarios/preset_grids.yaml") if s.name == "pillar_and_blocker_v0.15_o0.40_p0.05_off0.12")
    v = ([1.75, -1.3, 1.25], [0.35, -0.05, 0.45]); mk = lambda: HybridController(n_workers=int(os.environ.get("HYBRID_WORKERS", 1)))
    a = episode(spec, mk(), v, HALF, latency="none", t_end=7.0); b = episode(spec, mk(), v, HALF, t_end=7.0)
    write("4_measuring_time", pair(a, b, "World pauses to let it think", "World keeps moving",
          lambda s, right, t: ("COLLISION", RED) if s["hit"] else (("GRASPED", GREEN) if s["ok"] else None)))

def montage():  # four scenes solved by the policy, labelled, for the 45 s environment segment
    grid = {s.name: s for s in S.load_scenario_set("scenarios/preset_grids.yaml")}
    for k, (spec, lab) in enumerate([(HELD["mix_0074"], "Random scene"), (HELD["mix_0064"], "Random scene"), (HELD["mix_0023"], "Random scene"),
                                     (grid["plank_blocker_v0.20_o0.20_t4.0"], "Designed to block the easy grasp")]):
        ep = episode(spec, RLController("results/policies/ppo_b1300"), WIDE, (1920, 1080), stop=lambda m, t: m.t_success is not None, tail=1.5)
        def frames():
            for _, im, _ in ep:
                im = Image.open(im).convert("RGB"); head(im, lab); yield im
        write(f"part{k}", frames(), 0.3)

def safety():  # plain policy against the shielded one on one held-out scene, then the 214-scene totals
    from dyngrasp.rl.shield import ShieldedRLController
    spec = HELD[os.environ.get("SCENE", "mix_0042")]; size = (860, 600); ck = "results/policies/ppo_b1300"
    a = episode(spec, RLController(ck), WIDE, size, stop=lambda m, t: bool(m.collisions), tail=1.5)
    b = episode(spec, ShieldedRLController(ck), WIDE, size, stop=lambda m, t: m.t_success is not None, tail=2.0)
    assert a[-1][2]["hit"] and b[-1][2]["ok"] and not b[-1][2]["hit"]
    start = 2.5; fr = lambda ep: [e for e in ep if e[0] >= start]
    a, b = fr(a), fr(b); n = max(len(a), len(b)); total = int(float(os.environ.get("SECS", 13)) * FPS)
    def frames():
        for i in range(total):
            im = Image.new("RGB", (1920, 1080), "white"); d = ImageDraw.Draw(im)
            d.text((96, 60), "Can a safety check stop the crashes?", font=F(64, True), fill="black")
            for x, ep, l in ((80, a, "PPO alone"), (980, b, "PPO + safety check")):
                _, f, s = ep[min(i, len(ep) - 1)]; f = Image.open(f).convert("RGB"); head(f, l)
                if x == 80 and s["hit"]: pill(f, "COLLISION", RED, (430, 545))
                if x == 980 and s["ok"]: pill(f, "GRASPED", GREEN, (430, 545))
                im.paste(f, (x, 170))
            if i > 3.5 * FPS:
                for x, hit in ((510, 17), (1410, 2)):
                    d.text((x, 850), f"{hit} crashes", font=F(76, True), fill=RED if hit > 5 else GREEN, anchor="mm")
                    d.text((x, 935), "193 of 214 scenes solved", font=F(44), fill="black", anchor="mm")
            if i > 5.5 * FPS:
                d.text((960, 1025), "The catch: it ran out of time in 14 scenes, up from 1", font=F(36), fill=(85, 85, 85), anchor="mm")
            yield im
    print("episode frames", len(a) / FPS, len(b) / FPS); write("5d_safety", frames(), 0)

if __name__ == "__main__":
    for n in sys.argv[1:] or ["env", "blocker", "grader", "time"]: globals()[n]()
