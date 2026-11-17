"""Read the tactical ATD (Metrica FIFA/EPTS format) into numpy arrays indexed by video frame.

    ball, players, team = atd.load(meta_path, raw_path, pitch)
    ball     (N, 2)    float32, metres, NaN when there is no ball
    players  (N, S, 2) float32, metres, NaN when a track slot is empty
    team     (S,)      int8, 0 = home (H), 1 = away (A)

The raw file has one line per frame: `frame_id:x,y,s;x,y,s;...:bx,by,bs` with coordinates normalised to
[0, 1]. `frame_id` starts at 1, so video_frame = frame_id - 1 (DATA.md, "Frame alignment").
"""

import xml.etree.ElementTree as ET

import numpy as np

HOME, AWAY = 0, 1


def team_of_each_track(meta_path):
    """0 if the track slot belongs to the home team, 1 if away. The first team in the metadata is the home
    side (FIFA/EPTS convention). Same logic as `starter/baseline.py` in the official repository."""
    root = ET.parse(meta_path).getroot()
    team_ids = [team.get("id") for team in root.iter("Team")]
    if len(team_ids) != 2:
        raise ValueError("{}: expected 2 teams, found {}".format(meta_path, len(team_ids)))
    home_id = team_ids[0]
    slots = [player.get("teamId") for player in root.iter("Player")]
    if not slots:
        raise ValueError("{}: no Player entries".format(meta_path))
    return np.array([HOME if team_id == home_id else AWAY for team_id in slots], dtype=np.int8)


def load(meta_path, raw_path, pitch):
    team = team_of_each_track(meta_path)
    L, W = pitch
    with open(raw_path) as handle:
        n_frames = sum(1 for _ in handle)
    ball = np.full((n_frames, 2), np.nan, dtype=np.float32)
    players = np.full((n_frames, len(team), 2), np.nan, dtype=np.float32)
    with open(raw_path) as handle:
        for line in handle:
            parts = line.rstrip("\n").split(":")
            f = int(parts[0]) - 1                      # video_frame = frame_id - 1
            if not 0 <= f < n_frames:
                continue
            vals = np.array([g.split(",") for g in parts[1].split(";")], dtype=np.float32)   # 'NaN' -> nan
            players[f] = vals[:, :2] * (L, W)
            bx, by, _ = parts[2].split(",")
            if bx[0] != "N":
                ball[f] = float(bx) * L, float(by) * W
    return ball, players, team
