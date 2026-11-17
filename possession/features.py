"""Features from tracking only (players with their team, and the ball when present), sampled at 5 Hz.

Per-player features (`player_features`, PLAYER_NAMES), computed the same way for both teams so that swapping
the teams swaps H and A. "att" means towards the opponent's goal; positions are relative to the pitch centre.
    x_att, y            position (m)
    vx_att, vy, speed   velocity (m/s), from the positions 2 frames before and after
    d_ball              distance to the ball (m, capped at 60; 60 when there is no ball)
    ball_dx, ball_dy    position of the ball relative to the player (m)
    vrel_ball           speed of the ball relative to the player (m/s)
    opp1                distance to the nearest opponent (m, capped at 60)
    n_opp5              opponents within 5 m
    opp_converging      opponents within 15 m running towards the player (CONV_SPEED, CONV_COS)
    mate1               distance to the nearest team-mate (m, capped at 60)

Match-level features (`global_features`, GLOBAL_NAMES), one value per sample:
    ball                1 if the ball is observed, else 0
    ball_speed          m/s
    since_ball          s since the ball was last observed (capped at GAP_CAP_S)
    until_ball          s until the ball is next observed (capped at GAP_CAP_S)
    pace                mean speed of all players (m/s)
    still               share of players slower than 1 m/s
    out                 signed distance of the ball outside the pitch (m, negative inside)
    d_touchline         distance of the ball to the nearest touchline (m)
    d_goalline          distance of the ball to the nearest goal line (m)
    n_zone_all          players of both teams within R_ZONE of the ball
    by                  distance of the ball to the pitch's long axis (m)
Missing values (e.g. no ball) are set to 0; the `ball` column flags them.

Attacking direction is not given: for each team and half it is taken from the mean x of its players
over that half (the side a team defends is the side it stands on on average).
"""

import warnings

import numpy as np

FPS = 25
STEP = 5                 # frames between samples (5 Hz)
BLOCK = 4000             # samples per block (memory)
R_ZONE = 8.0             # m, radius around the ball for n_zone_all
CONV_COS = 0.7           # minimum cosine for "running towards"
CONV_SPEED = 2.0         # m/s minimum for "running"
GAP_CAP_S = 30.0         # s, cap of the time since/until the last/next ball observation
SMAX = 26                # track slots per team kept by the per-player model

GLOBAL_NAMES = ["ball", "ball_speed", "since_ball", "until_ball", "pace", "still", "out", "d_touchline",
                "d_goalline", "n_zone_all", "by"]
PLAYER_NAMES = ["x_att", "y", "vx_att", "vy", "speed", "d_ball", "ball_dx", "ball_dy", "vrel_ball",
                "opp1", "n_opp5", "opp_converging", "mate1"]


def attack_sign(players, team, halves, L):
    """Per frame, +1 if team 0 attacks towards x = L, else -1 (from the mean x of each team in each half)."""
    sg = np.ones(len(players), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for lo, hi in halves:
            c0 = np.nanmean(players[lo:hi, team == 0, 0])
            c1 = np.nanmean(players[lo:hi, team == 1, 0])
            sg[lo:hi] = 1.0 if c0 < c1 else -1.0
    return sg


def _ball_gap_times(present, step_s):
    """Seconds since the last and until the next sample with a ball (capped)."""
    n = len(present)
    since = np.zeros(n, np.float32)
    until = np.zeros(n, np.float32)
    c = GAP_CAP_S
    for i in range(n):
        c = 0.0 if present[i] else min(GAP_CAP_S, c + step_s)
        since[i] = c
    c = GAP_CAP_S
    for i in range(n - 1, -1, -1):
        c = 0.0 if present[i] else min(GAP_CAP_S, c + step_s)
        until[i] = c
    return since, until


def global_features(ball, players, pitch, step=STEP):
    """(T, 11) match-level features (GLOBAL_NAMES) at 5 Hz, and the sample index."""
    L, W = pitch
    N = len(players)
    idx = np.arange(0, N, step)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for b0 in range(0, len(idx), BLOCK):
            ii = idx[b0:b0 + BLOCK]
            ia = np.clip(ii - 2, 0, N - 1)
            ib = np.clip(ii + 2, 0, N - 1)
            P = players[ii].astype(np.float32)
            V = (players[ib] - players[ia]).astype(np.float32) / ((ib - ia)[:, None, None] / FPS + 1e-9)
            spd = np.linalg.norm(V, axis=2)
            B = ball[ii].astype(np.float32)
            BV = (ball[ib] - ball[ia]).astype(np.float32) / ((ib - ia)[:, None] / FPS + 1e-9)
            bp = np.isfinite(B[:, 0])
            dball = np.linalg.norm(P - B[:, None, :], axis=2)
            pace = np.nanmean(spd, 1)
            still = np.nanmean((spd < 1.0).astype(np.float32), 1)
            out_x = np.maximum(-B[:, 0], B[:, 0] - L)
            out_y = np.maximum(-B[:, 1], B[:, 1] - W)
            outside = np.maximum(out_x, out_y)
            d_touch = np.minimum(B[:, 1], W - B[:, 1])
            d_goal = np.minimum(B[:, 0], L - B[:, 0])
            nz = (dball <= R_ZONE).sum(1).astype(np.float32)
            g = np.stack([bp.astype(np.float32), np.linalg.norm(BV, axis=1), np.zeros(len(ii)), np.zeros(len(ii)),
                          pace, still, outside, d_touch, d_goal, nz, np.abs(B[:, 1] - W / 2)], 1)
            out.append(g)
    G = np.concatenate(out, 0).astype(np.float32)
    assert G.shape[1] == len(GLOBAL_NAMES)
    bp = np.isfinite(ball[idx, 0])
    since, until = _ball_gap_times(bp, step / FPS)
    G[:, 2] = since
    G[:, 3] = until
    G[~np.isfinite(G)] = 0.0       # missing (e.g. no ball) -> 0; the "ball" column flags it
    return G, idx


def player_features(ball, players, team, halves, pitch, step=STEP):
    """Per-player features X (T, 2, SMAX, 13) float16, mask M (T, 2, SMAX), match-level G (T, 11), sample index."""
    L, W = pitch
    N = len(players)
    idx = np.arange(0, N, step)
    sg0 = attack_sign(players, team, halves, L)
    ia, ib = np.clip(idx - 2, 0, N - 1), np.clip(idx + 2, 0, N - 1)
    P = players[idx].astype(np.float32)
    V = (players[ib] - players[ia]).astype(np.float32) / ((ib - ia)[:, None, None] / FPS + 1e-9)
    Bx = ball[idx].astype(np.float32)
    BV = (ball[ib] - ball[ia]).astype(np.float32) / ((ib - ia)[:, None] / FPS + 1e-9)
    sg = sg0[idx]
    T = len(idx)
    nf = len(PLAYER_NAMES)
    X = np.zeros((T, 2, SMAX, nf), np.float32)
    M = np.zeros((T, 2, SMAX), bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in (0, 1):
            sl = np.flatnonzero(team == k)[:SMAX]
            so = np.flatnonzero(team == 1 - k)
            s = (sg if k == 0 else -sg)[:, None]
            Pk, Vk = P[:, sl], V[:, sl]
            xa = (Pk[..., 0] - L / 2) * s
            yy = Pk[..., 1] - W / 2
            vxa = Vk[..., 0] * s
            vel = np.linalg.norm(Vk, axis=2)
            rel = Bx[:, None, :] - Pk
            dball = np.linalg.norm(rel, axis=2)
            bdx = rel[..., 0] * s
            bdy = rel[..., 1]
            vrel = np.linalg.norm(BV[:, None, :] - Vk, axis=2)
            Po, Vo = P[:, so], V[:, so]
            dv = Pk[:, :, None, :] - Po[:, None, :, :]
            dd = np.linalg.norm(dv, axis=3)
            dd_ = np.where(np.isfinite(dd), dd, np.inf)
            opp1 = dd_.min(2)
            n5 = (dd_ <= 5).sum(2).astype(np.float32)
            vo = np.linalg.norm(Vo, axis=2)
            cosang = (dv * Vo[:, None, :, :]).sum(3) / (dd * vo[:, None, :] + 1e-6)
            conv = ((cosang > CONV_COS) & (vo[:, None, :] > CONV_SPEED) & (dd < 15)).sum(2).astype(np.float32)
            dt = np.linalg.norm(Pk[:, :, None, :] - Pk[:, None, :, :], axis=3)
            dt = np.where(np.isfinite(dt) & (dt > 0), dt, np.inf)
            mate1 = dt.min(2)
            F = np.stack([xa, yy, vxa, Vk[..., 1], vel, dball, bdx, bdy, vrel, opp1, n5, conv, mate1], -1)
            pres = np.isfinite(Pk[..., 0])
            F[~np.isfinite(F)] = 0.0
            F[..., 5] = np.where(np.isfinite(dball), np.minimum(dball, 60), 60)     # no ball: far away
            F[..., 9] = np.minimum(np.where(np.isfinite(opp1), opp1, 60), 60)
            F[..., 12] = np.minimum(np.where(np.isfinite(mate1), mate1, 60), 60)
            X[:, k, :len(sl)] = F
            M[:, k, :len(sl)] = pres
    G, _ = global_features(ball, players, pitch, step)
    return X.astype(np.float16), M, G, idx
