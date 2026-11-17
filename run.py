"""Regenerate the submission file from the provided tactical ATD. Deterministic.

    python run.py --data /path/to/data_bundle [--out MAD-R-ID.csv] [--device cpu|cuda]

--data is the folder the challenge data was unpacked into (the one `MTAH_DATA_DIR` points to in the
official repository: it contains `tactical/`). Read: the tactical ATD (metadata + raw tracking) and the
Smart Tagging (only its kick-off phases).
Prints the sha256 of the file it writes.
"""

import argparse
import hashlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = [os.path.join(ROOT, "weights", f"{name}_s{s}.pt") for name in ("aux", "carrier") for s in range(5)]
COST_HA, COST_D = 16.0, 16.0
HALF_NAMES = ("1st Half", "2nd Half")     # as in the Smart Tagging


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="data bundle folder (otherwise the MTAH_DATA_DIR environment variable)")
    ap.add_argument("--out", default="MAD-R-ID.csv")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.data:
        os.environ["MTAH_DATA_DIR"] = args.data
    sys.path[:0] = [ROOT, os.path.join(ROOT, "evaluation")]

    import pandas as pd
    import torch
    import possession_metrics as pm
    from games import GAME, GAMES, half_video_blocks, require
    from possession import atd, decode, model, tagging

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

    meta_path, raw_path = require(["atd_meta", "atd_raw"], GAME)
    ball, players, team = atd.load(meta_path, raw_path, tuple(GAMES[GAME]["pitch"]))
    halves = [(a, b + 1) for _, a, b in half_video_blocks(GAME)]   # [lo, hi) in video frames

    Ps = [model.Network(w, args.device).predict(ball.astype(float), players.astype(float), team, halves,
                                                tuple(GAMES[GAME]["pitch"])) for w in WEIGHTS]
    P = model.combine(Ps)

    # Play in each half starts with its Smart Tagging kick-off phase: before it, dead ball; from it, the model.
    starts = tagging.kickoff_phase_starts(require(["smart_tagging"], GAME)[0])
    N = GAMES[GAME]["n_video_frames"]
    out = np.full(N, decode.X, np.int8)                     # X outside the two halves (not graded)
    segments = []
    for (lo, hi), name in zip(halves, HALF_NAMES):
        if name not in starts:
            print(f"warning: no '{name}' kick-off phase in the Smart Tagging; decoding the whole half", file=sys.stderr)
        start = min(max(lo, starts.get(name, lo)), hi)
        out[lo:start] = decode.D
        segments.append((start, hi))
    lab = decode.viterbi(P, segments, COST_HA, COST_D)
    for lo, hi in segments:
        out[lo:hi] = lab[lo:hi]

    labels = np.array(list(pm.LABELS))
    # "\n" explicitly: pandas would otherwise use the OS line ending and the file would differ across systems.
    pd.DataFrame({"frame": np.arange(N), "label": labels[out]}).to_csv(args.out, index=False, lineterminator="\n")
    problem = pm.validate_submission(pm.read_label_csv(args.out), N)
    sha = hashlib.sha256(open(args.out, "rb").read()).hexdigest()
    print(f"{args.out}: {'valid' if not problem else problem} · sha256 {sha}")


if __name__ == "__main__":
    main()
