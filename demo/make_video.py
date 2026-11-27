"""A video of the model at work on the public match: the panoramic video of SoccerTrack v2, what the model sees
(the degraded tracking) and, frame by frame, who it says has the ball against the provider's ground truth.

    python demo/public_match.py --match 128057 --noise-seed 101          # writes demo_out/128057_s101.csv
    python demo/make_video.py --match 128057 --noise-seed 101 --video <128057_panorama_1st_half.mp4> --out m7.mp4

Needs opencv-python, Pillow and ffmpeg on the PATH (or --ffmpeg). By default the clip is the 40 seconds from
minute 10 of the first half, fixed before looking at the result. On M7 with noise seed 101 its frame agreement
(94%) is the median over all 40-second windows of the half, so it is a typical stretch, not the best one.
In SoccerTrack v2 (v1.2) the first-half video frame k is game-state frame k, so the CSV rows line up with the video.
"""

import argparse
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, VH, PH = 1600, 250, 300                      # output width, video band height, panel height
HOME, AWAY, DEAD, BALL = (236, 234, 226), (45, 106, 168), (150, 150, 150), (255, 214, 64)
INK, PAPER, ACCENT, RED = (26, 26, 26), (245, 243, 238), (35, 150, 140), (178, 86, 58)
NAMES = {"H": "WHITE (home)", "A": "BLUE (away)", "D": "DEAD BALL", "X": "-"}
COL = {"H": HOME, "A": AWAY, "D": DEAD, "X": (220, 220, 220)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="128057")
    ap.add_argument("--noise-seed", type=int, default=101)
    ap.add_argument("--video", required=True, help="the first-half panoramic video of the match")
    ap.add_argument("--st-dir", default=os.path.join(ROOT, "data_external", "soccertrack"))
    ap.add_argument("--csv-dir", default=os.path.join(ROOT, "demo_out"))
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--start", type=int, default=10 * 60 * 25, help="first frame (default: minute 10)")
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--ffmpeg", default="ffmpeg")
    args = ap.parse_args()
    os.environ["MTAH_ST_DIR"] = args.st_dir
    os.environ.setdefault("MTAH_TRAIN_CACHE", os.path.join(ROOT, "cache"))
    sys.path[:0] = [ROOT, os.path.join(ROOT, "training")]
    import cv2
    import pandas as pd
    from PIL import Image, ImageDraw, ImageFont
    import external as EX
    import noise as NO

    df = pd.read_csv(os.path.join(args.csv_dir, f"{args.match}_s{args.noise_seed}.csv"))
    c = EX.case("soccertrack", args.match)
    seen = NO.degrade_case(c, "dev", args.noise_seed)
    lo, hi = c["halves"][0]
    n = int(args.seconds * 25)
    a = lo + args.start
    b = a + n
    truth, pred = df.truth.values, df.prediction.values
    pH, pA = df.p_H.values, df.p_A.values
    print(f"frames {a}-{b} ({a / 25 / 60:.1f}-{b / 25 / 60:.1f} min), agreement in the clip {np.mean(truth[a:b] == pred[a:b]):.0%}")

    try:
        f_b = ImageFont.truetype("segoeuib.ttf", 30)
        f_m = ImageFont.truetype("consola.ttf", 16)
    except OSError:
        f_b = f_m = ImageFont.load_default()
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, a)
    ff = subprocess.Popen([args.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{VH + PH}", "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "27",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    L, Wd = c["pitch"]
    mx, my, ms = 24, 40, 3.2                          # minimap origin and scale (px per m)
    tx0, tx1 = 480, W - 30                            # timelines
    span = 20 * 25                                    # +-20 s around the playhead

    def strip(d, y, lab, k, name):
        d.text((tx0, y - 22), name, font=f_m, fill=(90, 90, 90))
        for x in range(tx0, tx1):
            f = int(k + (x - (tx0 + tx1) / 2) / (tx1 - tx0) * 2 * span)
            if lo <= f < hi:
                d.line([(x, y), (x, y + 26)], fill=COL[lab[f]])
        d.rectangle((tx0, y, tx1, y + 26), outline=(170, 170, 170))

    for k in range(a, b):
        ok, fr = cap.read()
        if not ok:
            break
        fr = cv2.resize(fr, (W, int(W * fr.shape[0] / fr.shape[1])), interpolation=cv2.INTER_AREA)
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        img = Image.new("RGB", (W, VH + PH), PAPER)
        img.paste(Image.fromarray(fr[22:22 + VH]), (0, 0))
        d = ImageDraw.Draw(img)
        y0 = VH
        # what the model sees
        d.text((mx, y0 + 12), "WHAT THE MODEL SEES: degraded tracking", font=f_m, fill=(90, 90, 90))
        top = y0 + my
        d.rectangle((mx, top, mx + L * ms, top + Wd * ms), fill=(58, 125, 68), outline=INK)
        d.line([(mx + L / 2 * ms, top), (mx + L / 2 * ms, top + Wd * ms)], fill=(150, 200, 150))
        for j, (x, y) in enumerate(seen["players"][k]):
            if np.isfinite(x) and np.isfinite(y):
                px, py = mx + x * ms, top + (Wd - y) * ms           # y = 0 is the near touchline (bottom of the video)
                d.ellipse((px - 5, py - 5, px + 5, py + 5), fill=HOME if seen["team"][j] == 0 else AWAY, outline=INK)
        bx, by = seen["ball"][k][:2]
        if np.isfinite(bx) and np.isfinite(by):
            px, py = mx + bx * ms, top + (Wd - by) * ms
            d.ellipse((px - 4, py - 4, px + 4, py + 4), fill=BALL, outline=INK)
        else:
            d.text((mx + 6, top + Wd * ms - 22), "ball not tracked", font=f_m, fill=(255, 255, 255))
        # who has the ball
        for i, (name, lab) in enumerate((("MODEL", pred[k]), ("TRUTH", truth[k]))):
            x = tx0 + i * 320
            d.text((x, y0 + 12), name, font=f_m, fill=ACCENT if name == "MODEL" else (90, 90, 90))
            d.rounded_rectangle((x, y0 + 34, x + 295, y0 + 84), radius=6, fill=COL[lab], outline=INK)
            d.text((x + 14, y0 + 42), NAMES[lab], font=f_b, fill=INK if lab != "A" else (255, 255, 255))
        same = pred[k] == truth[k]
        d.text((tx0 + 650, y0 + 44), "agree" if same else "disagree", font=f_b, fill=ACCENT if same else RED)
        d.text((tx0 + 860, y0 + 12), "P(white)  P(blue)", font=f_m, fill=(90, 90, 90))
        for i, (p, col) in enumerate(((pH[k], HOME), (pA[k], AWAY))):
            x = tx0 + 860 + i * 90
            d.rectangle((x, y0 + 34, x + 70, y0 + 84), outline=(170, 170, 170))
            d.rectangle((x, y0 + 84 - 50 * p, x + 70, y0 + 84), fill=col, outline=INK)
        strip(d, y0 + 140, pred, k, "MODEL  (+-20 s)")
        strip(d, y0 + 210, truth, k, "TRUTH  (provider's per-frame possession)")
        xm = (tx0 + tx1) // 2
        d.line([(xm, y0 + 112), (xm, y0 + 242)], fill=INK, width=2)
        d.text((mx, y0 + PH - 26), f"SoccerTrack v2 - match {args.match} (CC BY 4.0) - held out: never used to train or "
               f"choose anything - minute {k / 25 / 60:05.2f}", font=f_m, fill=(90, 90, 90))
        ff.stdin.write(np.asarray(img).tobytes())
    ff.stdin.close()
    ff.wait()
    print(args.out)


if __name__ == "__main__":
    main()
