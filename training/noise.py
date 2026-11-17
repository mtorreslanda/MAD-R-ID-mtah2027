"""Degrade clean external tracking so that it looks like automatic broadcast-style tracking.

External tracking (Sportec, SoccerTrack) is much cleaner than an automatic tracker: the ball is almost always
there and players are never lost. Training on it as-is would teach the network to rely on a ball it will not
have. Every (match, seed) draws its own noise parameters from fixed ranges, which come from external
sources only:

- RANGES_LIT (used for training): published accuracy of optical tracking (Linke, Link & Lames 2020), ball
  absence tied to stoppages and slow play (Vidal-Codina et al. 2022), off-camera players in broadcast
  tracking; wide ranges where nothing is published (ball gaps, jumps, flicker).
- RANGES_SC (half of the development draws): same players, ball ranges widened to cover what SkillCorner
  open data (automatic broadcast tracking of other matches, MIT licence) shows: share of frames without
  ball, gap lengths, flicker, jumps, ball outside the pitch.

What is degraded: player smoothing and slow error, missing players, ball smoothing and slow error, ball gaps
(start rate depends on the pace of play, log-normal lengths), lost high balls (> 1.5 m), short flickers of
ball inside gaps, false ball jumps 5-30 m away, ball outside the pitch.
"""

import numpy as np

FPS = 25

# (min, max[, "log"]): uniform or log-uniform draw. Key order matters (draw order of the generator).
RANGES_LIT = dict(
    player_err=(0.1, 0.6),           # m, slow error
    player_smooth=(1, 60, "log"),    # frames of moving average
    player_missing=(0.0, 0.15),      # share of player-frames without data
    ball_err=(0.1, 1.0, "log"),      # m, slow error
    ball_smooth=(1, 9),              # frames
    absent=(0.10, 0.70),             # share of frames without ball
    gap_median=(1.0, 20.0, "log"),   # s, median gap length
    gap_ratio=(2.0, 4.0),            # p90 / median gap length
    pace_dependence=(0.0, 1.0),      # 0 = gaps independent of play; 1 = mostly when play is slow
    pace0=(0.8, 1.6),                # m/s, centre of the logistic dependence
    jumps=(0.0, 0.005),              # share of frames starting a false detection far away
    outside=(0.0, 0.03),             # share of present ball placed outside the pitch
    flicker=(0.0, 0.25),             # share of ball segments that are flashes < 0.5 s
    high=(0.0, 1.0),                 # probability of losing high balls (> 1.5 m)
)

# Ball ranges measured once on the 20 matches of SkillCorner open data (A-League 2024/25, MIT licence), on the
# frames with tracking: each range goes from the minimum per-match value x 0.75 to the maximum x 1.25; the share
# of frames without ball and the gap lengths span from "camera cuts excluded" to "camera cuts included"; the
# pace dependence is (0.5, 1) because there the ball is missing over three times as often in slow play as in
# fast play. The values are kept verbatim so that the development draws are reproducible.
RANGES_SC = dict(RANGES_LIT)
RANGES_SC.update(
    absent=(0.10963961749854775, 0.5925673442406214),
    gap_median=(1.7999999999999998, 10.625, "log"),
    gap_ratio=(1.3863636363636362, 12.54044117647059),
    pace_dependence=(0.5, 1.0),
    flicker=(0.00802139037433155, 0.06578947368421052),
    jumps=(0.0, 0.00032547845332638975),
    outside=(0.002050274941084053, 0.018706469222563846),
)


def draw(ranges, rng):
    p = {}
    for k, r in ranges.items():
        lo, hi = r[0], r[1]
        if len(r) > 2 and r[2] == "log":
            p[k] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            p[k] = float(rng.uniform(lo, hi))
    p["player_smooth"] = int(round(p["player_smooth"]))
    p["ball_smooth"] = int(round(p["ball_smooth"]))
    p["high"] = bool(rng.random() < p["high"])
    return p


def _movavg(x, w):
    if w <= 1:
        return x
    k = np.ones(w) / w
    out = x.copy()
    for c in range(x.shape[1]):
        v = x[:, c]
        ok = np.isfinite(v)
        num = np.convolve(np.where(ok, v, 0), k, "same")
        den = np.convolve(ok.astype(float), k, "same")
        out[:, c] = np.where(ok, num / np.maximum(den, 1e-9), np.nan)
    return out


def _slow_error(rng, N, sigma, step=FPS):
    nk = N // step + 3
    knots = rng.normal(0, sigma, nk)
    e = np.interp(np.arange(N), np.arange(nk) * step, knots)
    return np.convolve(e, np.ones(step) / step, "same")


def _pace(players):
    v = np.linalg.norm(np.diff(players, axis=0), axis=2) * FPS
    with np.errstate(all="ignore"):
        ms = np.nanmean(np.where(np.isfinite(v), v, np.nan), axis=1)
    ms = np.r_[ms, ms[-1:]]
    ms = np.nan_to_num(ms, nan=np.nanmedian(ms))
    return np.convolve(ms, np.ones(2 * FPS) / (2 * FPS), "same")


def degrade(c, ranges, seed):
    """Degraded inputs of an external case (see external.case): dict(ball, players, team, halves, pitch)."""
    rng = np.random.default_rng(seed)
    p = draw(ranges, rng)
    b3 = c["ball3"]
    N = len(b3)
    L, W = c["pitch"]
    # players
    pl = c["players"].copy()
    S = pl.shape[1]
    pl = np.stack([_movavg(pl[:, s], p["player_smooth"]) for s in range(S)], 1)
    for s in range(S):
        for d in (0, 1):
            pl[:, s, d] += _slow_error(rng, N, p["player_err"])
    present = np.isfinite(pl[:, :, 0])
    target = int(p["player_missing"] * present.sum())
    gone_p = 0
    while gone_p < target:
        s, f = rng.integers(0, S), rng.integers(0, N)
        Lr = int(rng.integers(25, 250))
        gone_p += int(np.isfinite(pl[f:f + Lr, s, 0]).sum())
        pl[f:f + Lr, s] = np.nan
    # ball: smoothing + slow error
    ball = _movavg(b3[:, :2].copy(), p["ball_smooth"])
    for d in (0, 1):
        ball[:, d] += _slow_error(rng, N, p["ball_err"])
    # gaps: start process whose rate depends on the pace of play (constant / logistic mixture)
    r = _pace(pl)
    logi = 1.0 / (1.0 + np.exp((r - p["pace0"]) / 0.3))
    shape = (1 - p["pace_dependence"]) + p["pace_dependence"] * logi / max(1e-6, logi.mean())
    high = np.zeros(N, bool)
    if p["high"] and np.nanmax(b3[:, 2]) > 0:
        high = b3[:, 2] > 1.5
    already = high | ~np.isfinite(ball[:, 0])
    play = np.zeros(N, bool)
    for lo, hi in c["halves"]:
        play[lo:hi] = True
    med = p["gap_median"] * FPS
    sig = np.log(p["gap_ratio"]) / 1.2816
    EL = med * np.exp(sig ** 2 / 2)
    U = rng.random(N)
    Ls = rng.lognormal(np.log(med), sig, size=N // 4 + 10)

    def simulate(scale):
        pf = np.clip(scale * shape, 0, 0.97)
        lam = pf / ((1 - pf) * EL)
        g = already.copy()
        t, j = 0, 0
        while t < N:
            if U[t] < lam[t]:
                Lg = int(max(1, Ls[j % len(Ls)]))
                j += 1
                g[t:t + Lg] = True
                t += Lg
            else:
                t += 1
        return g
    # the target absent share is measured inside the halves; the rate scale is found by bisection (6 steps)
    lo_, hi_ = 0.0, 3.0
    gone = simulate(0.0)
    if gone[play].mean() < p["absent"]:
        for _ in range(6):
            mid = (lo_ + hi_) / 2
            gone = simulate(mid)
            if gone[play].mean() < p["absent"]:
                lo_ = mid
            else:
                hi_ = mid
        gone = simulate((lo_ + hi_) / 2)
    # flicker: short flashes of ball inside the gaps (< 0.5 s)
    if p["flicker"] > 0:
        d = np.diff(np.r_[0, (~gone).astype(np.int8), 0])
        n_seg = max(1, int((d == 1).sum()))
        n_flash = int(n_seg * p["flicker"] / max(1e-6, 1 - p["flicker"]))
        gaps = np.flatnonzero(gone & np.isfinite(ball[:, 0]))
        if len(gaps) and n_flash:
            for f in rng.choice(gaps, size=min(n_flash, len(gaps)), replace=False):
                gone[f:f + int(rng.integers(1, 12))] = False
    ball[gone] = np.nan
    pres = np.flatnonzero(np.isfinite(ball[:, 0]))
    # jumps: short false detections far from the real ball
    n_j = rng.binomial(len(pres), p["jumps"]) if len(pres) else 0
    for f in rng.choice(pres, size=n_j, replace=False) if n_j else []:
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(5, 30)
        Lr = int(rng.integers(1, 6))
        ball[f:f + Lr] += np.array([np.cos(ang), np.sin(ang)]) * dist
    # ball outside the pitch: 0.5-3 s segments beyond a line
    goal = int(p["outside"] * len(pres))
    done = 0
    while done < goal and len(pres):
        f = int(rng.choice(pres))
        Lr = int(rng.integers(FPS // 2, 3 * FPS))
        ix = np.arange(f, min(N, f + Lr))
        ix = ix[np.isfinite(ball[ix, 0])]
        if rng.random() < 0.5:
            ball[ix, 1] = -rng.uniform(2.5, 6) if rng.random() < 0.5 else W + rng.uniform(2.5, 6)
        else:
            ball[ix, 0] = -rng.uniform(2.5, 6) if rng.random() < 0.5 else L + rng.uniform(2.5, 6)
        done += max(1, len(ix))
    return dict(ball=ball, players=pl, team=c["team"], halves=c["halves"], pitch=c["pitch"])


def degrade_case(c, family, seed):
    """family "lit" (training) or "dev" (development: even seeds RANGES_LIT, odd seeds RANGES_SC)."""
    if family == "dev":
        ranges = RANGES_LIT if seed % 2 == 0 else RANGES_SC
    else:
        ranges = RANGES_LIT
    return degrade(c, ranges, seed)
