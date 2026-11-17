"""External training data (other matches, public licences), in the challenge's format.

- Sportec / DFL open data (Bassek et al. 2025, CC BY 4.0): 7 Bundesliga and 2. Bundesliga matches, TRACAB
  tracking at 25 fps.
  Labels: the provider's per-frame `BallStatus` (alive / dead) and `BallPossession` (home / away).
  Folder: MTAH_SPORTEC_DIR (the DFL_*.xml files, e.g. from the pysport/idsse-data mirror).
- SoccerTrack v2 (Scott et al. 2025, CC BY 4.0, huggingface.co/datasets/atomscott/soccertrack-v2, v1.2):
  university matches. Labels: the per-frame `ballStatus` (HOME / AWAY / NEUTRAL / BALLOUT) of the
  provider's tracking file distributed with the dataset (8 of the 10 matches carry an owner).
  Folder: MTAH_ST_DIR (with raw/ and ball/).

    c = case("sportec", "J03WPY")
    c["truth"] (N,) int8 H/A/D/X · c["players"] (N, S, 2) · c["ball3"] (N, 3) · c["team"] · c["halves"] · c["pitch"]

Coordinates are converted to the ATD convention: metres, origin in a corner (0..L, 0..W).
Loose ball: while the ball is alive and nobody owns it, possession stays with the last owner (before the
first owner of a match, with that first owner).
"""

import glob
import os
import re
import xml.etree.ElementTree as ET

import numpy as np

H, A, D, X = 0, 1, 2, 3
FPS = 25
SPORTEC_DIR = os.environ.get("MTAH_SPORTEC_DIR", "data_external/sportec")
ST_DIR = os.environ.get("MTAH_ST_DIR", "data_external/soccertrack")
CACHE = os.environ.get("MTAH_TRAIN_CACHE", "cache")


# ------------------------------------------------------------------------------------------------ Sportec
def _sportec_file(kind, mid):
    return glob.glob(os.path.join(SPORTEC_DIR, "DFL_{}_*{}.xml".format(kind, mid)))[0]


def _sportec_meta(mid):
    root = ET.parse(_sportec_file("02_01_matchinformation", mid)).getroot()
    gen = root.find(".//General")
    env = root.find(".//Environment")
    teams = {t.get("TeamId"): [p.get("PersonId") for p in t.iter("Player")] for t in root.iter("Team")}
    return dict(home=gen.get("HomeTeamId"), teams=teams, pitch=(float(env.get("PitchX")), float(env.get("PitchY"))))


def load_sportec(mid):
    m = _sportec_meta(mid)
    L, W = m["pitch"]
    sections, people = {}, {}
    for _, el in ET.iterparse(_sportec_file("04_03_positions_raw_observed", mid), events=("end",)):
        if el.tag != "FrameSet":
            continue
        sec, team, pid = el.get("GameSection"), el.get("TeamId"), el.get("PersonId")
        fr = el.findall("Frame")
        n = np.array([int(f.get("N")) for f in fr])
        if team == "BALL":
            arr = np.array([[float(f.get("X")), float(f.get("Y")), float(f.get("Z") or 0),
                             int(f.get("BallPossession") or 0), int(f.get("BallStatus") or 0)] for f in fr])
            sections.setdefault(sec, {})["ball"] = (n, arr)
        elif team != "referee" and team in m["teams"]:
            people.setdefault(sec, []).append((team, pid, n, np.array([[float(f.get("X")), float(f.get("Y"))] for f in fr])))
        el.clear()
    order = [s for s in ("firstHalf", "secondHalf", "firstHalfExtra", "secondHalfExtra") if s in sections]
    pids = sorted({(t, p) for s in order for t, p, _, _ in people[s]})
    slot = {tp: i for i, tp in enumerate(pids)}
    blocks, halves, off = [], [], 0
    for s in order:                               # the halves one after the other on a single timeline
        bn, barr = sections[s]["ball"]
        n0, n1 = bn.min(), bn.max() + 1
        N = n1 - n0
        players = np.full((N, len(pids), 2), np.nan, np.float32)
        for t, p, n, xy in people[s]:
            players[n - n0, slot[(t, p)]] = xy
        ball = np.full((N, 5), np.nan)
        ball[bn - n0] = barr
        blocks.append((players, ball))
        halves.append((off, off + N))
        off += N
    players = np.concatenate([b[0] for b in blocks])
    ball = np.concatenate([b[1] for b in blocks])
    players[..., 0] += L / 2                      # centre -> corner
    players[..., 1] = W / 2 - players[..., 1]
    bxy = np.c_[ball[:, 0] + L / 2, W / 2 - ball[:, 1], ball[:, 2]]
    team = np.array([0 if t == m["home"] else 1 for t, _ in pids], np.int8)
    poss = np.where(ball[:, 3] == 1, 0, np.where(ball[:, 3] == 2, 1, -1)).astype(np.int8)
    return dict(players=players, team=team, ball=bxy.astype(np.float32), possession=poss, alive=ball[:, 4] == 1,
                halves=np.array(halves), pitch=np.array([L, W]))


# ------------------------------------------------------------------------------------------------ SoccerTrack
_FRAME = re.compile(r'<frame [^>]*frameNumber="(\d+)" eventPeriod="(\w+)" ballStatus="(\w+)"')
_OBJ = re.compile(r'<(player|ball) playerId="(\w+)" loc="\[([-\d.e]+), ([-\d.e]+)\]"')
_HALVES = {"FIRST_HALF": "1st", "SECOND_HALF": "2nd"}
_STATUS = {"HOME": 0, "AWAY": 1, "NEUTRAL": -1, "INPLAY": -1, "BALLOUT": -2}


def _st_parse_xml(m):
    out = {h: {"status": [], "ball": [], "pl": []} for h in _HALVES.values()}
    cur = None
    with open(f"{ST_DIR}/raw/{m}/{m}_tracker_box_data.xml", encoding="utf-8") as fh:
        for line in fh:
            g = _FRAME.search(line)
            if g:
                h = _HALVES.get(g.group(2))
                cur = out[h] if h else None
                if cur is not None:
                    cur["status"].append(_STATUS[g.group(3)])
                    cur["ball"].append((np.nan, np.nan))
                    cur["pl"].append({})
                continue
            if cur is None:
                continue
            g = _OBJ.search(line)
            if g:
                xy = (float(g.group(3)) * 105 - 52.5, float(g.group(4)) * 68 - 34)
                if g.group(1) == "ball":
                    cur["ball"][-1] = xy
                else:
                    cur["pl"][-1][g.group(2)] = xy
    return out


def _st_teams(m):
    txt = open(f"{ST_DIR}/raw/{m}/{m}_tracker_box_metadata.xml", encoding="utf-8").read()
    side = {t: s for t, s in re.findall(r'<team id="(\d+)"[^>]*side="(\w+)"', txt)}
    return {p: (0 if side[t] == "home" else 1) for p, t in re.findall(r'<player id="(\d+)"[^>]*teamId="(\d+)"', txt)}


def _st_offset(xml_ball, npz_x, max_off=200):
    """Offset o with xml[i] = video[i + o]: the provider file is not re-aligned to the video in v1.2, the
    ball/ files are; the offset that best matches the ball x is used."""
    a = np.asarray(xml_ball)[:, 0]
    best = (np.inf, 0)
    for o in range(-max_off, max_off + 1):
        i0, i1 = max(0, -o), min(len(a), len(npz_x) - o)
        if i1 - i0 < 1000:
            continue
        d = np.abs(a[i0:i1] - npz_x[i0 + o:i1 + o])
        d = d[np.isfinite(d)]
        if len(d) > 1000:
            best = min(best, (np.median(d), o))
    return best[1]


def load_soccertrack(m):
    xml, team_of = _st_parse_xml(m), _st_teams(m)
    pids = sorted(team_of, key=lambda p: (team_of[p], p))
    col = {p: i for i, p in enumerate(pids)}
    parts, halves, start = [], [], 0
    for h in ("1st", "2nd"):
        zb = np.load(f"{ST_DIR}/ball/{m}_{h}_ball.npz")
        N = len(zb["frame"])
        o = _st_offset(xml[h]["ball"], np.where(zb["status"] >= 0, zb["x"], np.nan).astype(float))
        pl = np.full((N, len(pids), 2), np.nan)
        st = np.full(N, -2, np.int8)
        for i, (s, d) in enumerate(zip(xml[h]["status"], xml[h]["pl"])):
            v = i + o
            if 0 <= v < N:
                st[v] = s
                for p, xy in d.items():
                    if p in col:
                        pl[v, col[p]] = xy
        ball = np.stack([zb["x"], zb["y"], np.zeros(N)], 1).astype(float)
        ball[zb["status"] < 0] = np.nan
        parts.append((pl, st, ball))
        halves.append((start, start + N))
        start += N
    status = np.concatenate([p[1] for p in parts])
    return dict(players=np.concatenate([p[0] for p in parts]), ball=np.concatenate([p[2] for p in parts]),
                team=np.array([team_of[p] for p in pids], np.int8), halves=np.array(halves),
                alive=status > -2, possession=np.where(status >= 0, status, -1).astype(np.int8))


def _interp_held(xy, max_gap=2 * FPS):
    """SoccerTrack repeats a position between updates: keep the frames where it changes and interpolate
    linearly between them (gaps longer than max_gap stay empty)."""
    xy = xy.copy()
    ok = np.isfinite(xy[:, 0])
    ch = np.r_[True, (np.abs(np.diff(xy, axis=0)).sum(1) > 1e-9)] & ok
    idx = np.flatnonzero(ch)
    if len(idx) < 2:
        return xy
    out = np.full_like(xy, np.nan)
    for d in (0, 1):
        out[:, d] = np.interp(np.arange(len(xy)), idx, xy[idx, d])
    for a, g in zip(idx[:-1], np.diff(idx)):
        if g > max_gap:
            out[a + 1:a + g] = np.nan
    out[:idx[0]] = np.nan
    out[idx[-1] + 1:] = np.nan
    out[~ok] = np.nan
    return out


def _ffill_owner(own, alive):
    """Owner 0/1 with -1 = none: carry the last owner forward while the ball is alive (loose ball); alive
    frames before the first owner take that first owner."""
    out = own.copy()
    last = -1
    for i in range(len(out)):
        if not alive[i]:
            last = -1 if out[i] < 0 else last
            continue
        if out[i] >= 0:
            last = out[i]
        else:
            out[i] = last
    first = out[alive & (out >= 0)]
    if len(first):
        out[alive & (out < 0)] = first[0]
    return out


def _load_cached(source, m):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, f"{source}_{m}.npz")
    if not os.path.exists(p):
        np.savez(p, **(load_sportec(m) if source == "sportec" else load_soccertrack(m)))
    z = np.load(p)
    return {k: z[k] for k in z.files}


def case(source, m):
    """Ground truth H/A/D/X per frame and clean inputs of one external match."""
    d = _load_cached(source, m)
    alive = d["alive"].astype(bool)
    own = _ffill_owner(d["possession"].astype(np.int8), alive)
    if source == "sportec":
        ball = d["ball"].astype(float)
        pitch = tuple(d["pitch"].tolist())
        players = d["players"].astype(float)
    else:
        b = d["ball"].astype(float)
        ball = np.c_[b[:, 0] + 52.5, 34 - b[:, 1], np.zeros(len(b))]
        pitch = (105.0, 68.0)
        players = d["players"].astype(float)
        players = np.stack([_interp_held(players[:, j]) for j in range(players.shape[1])], 1)
        ball = np.c_[_interp_held(ball[:, :2]), ball[:, 2]]
        players = np.stack([players[..., 0] + 52.5, 34 - players[..., 1]], -1)
    N = len(alive)
    truth = np.full(N, X, np.int8)
    for lo, hi in d["halves"]:
        seg = np.where(alive[lo:hi], own[lo:hi], D)
        truth[lo:hi] = np.where(seg < 0, D, seg)
    return dict(source=source, m=m, truth=truth, ball3=ball, players=players, team=d["team"].astype(np.int8),
                halves=[tuple(map(int, h)) for h in d["halves"]], pitch=pitch)
