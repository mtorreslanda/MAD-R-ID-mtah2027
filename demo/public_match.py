"""Run MAD-R-ID on a public match with ground truth: SoccerTrack v2 (CC BY 4.0).

    python demo/download_soccertrack.py --match 128057          # tracking + labels (about 230 MB)
    python demo/public_match.py --match 128057 --noise-seed 101 --out demo_out

SoccerTrack v2 match M7 (128057) was never used to train the networks or to choose anything: it was the
held-out test match. Its tracking is clean (annotated), so it is first degraded with the same noise model used
for training (training/noise.py, "dev" family: even seeds use published tracking-accuracy ranges, odd seeds the
ranges measured on SkillCorner open data) to look like automatic tracking. Then exactly the submission
pipeline runs: features -> 10 networks -> geometric mean -> Viterbi 16/16, and the result is scored with the
challenge's metrics against the provider's per-frame possession.

Writes <out>/<match>_s<seed>.csv (frame, truth, prediction, p_H, p_A, p_D) and prints the scores.
"""

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--match", default="128057")
    ap.add_argument("--st-dir", default=os.path.join(ROOT, "data_external", "soccertrack"),
                    help="SoccerTrack v2 folder with raw/ and ball/ (see demo/download_soccertrack.py)")
    ap.add_argument("--noise-seed", type=int, nargs="+", default=[100, 101, 102, 103])
    ap.add_argument("--clean", action="store_true", help="also run on the clean (annotated) tracking")
    ap.add_argument("--out", default=os.path.join(ROOT, "demo_out"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    os.environ["MTAH_ST_DIR"] = args.st_dir
    os.environ.setdefault("MTAH_TRAIN_CACHE", os.path.join(ROOT, "cache"))
    sys.path[:0] = [ROOT, os.path.join(ROOT, "training"), os.path.join(ROOT, "evaluation")]

    import pandas as pd
    import external as EX
    import noise as NO
    import possession_metrics as pm
    from possession import decode, model
    from run import COST_D, COST_HA, WEIGHTS

    os.makedirs(args.out, exist_ok=True)
    c = EX.case("soccertrack", args.match)
    nets = [model.Network(w, args.device) for w in WEIGHTS]
    runs = [("clean", None)] if args.clean else []
    runs += [(f"s{s}", s) for s in args.noise_seed]
    labels = np.array(list(pm.LABELS))
    for name, seed in runs:
        if seed is None:
            inp = dict(ball=c["ball3"][:, :2], players=c["players"], team=c["team"], halves=c["halves"], pitch=c["pitch"])
        else:
            inp = NO.degrade_case(c, "dev", seed)
        P = model.combine([n.predict(inp["ball"].astype(float), inp["players"].astype(float), inp["team"],
                                     inp["halves"], inp["pitch"]) for n in nets])
        lab = decode.viterbi(P, c["halves"], COST_HA, COST_D)
        r = pm.evaluate(c["truth"], lab)
        ball_seen = np.isfinite(inp["ball"][:, 0])[c["truth"] != decode.X].mean()
        print(f"{args.match} {name}: spellF1 {r['spell_f1_mean']:.3f} · macroF1 {r['macro_f1']:.3f} · "
              f"possessions {r['n_pred_spells']} predicted / {r['n_gt_spells']} true · ball visible {ball_seen:.0%}")
        pd.DataFrame({"frame": np.arange(len(lab)), "truth": labels[c["truth"]], "prediction": labels[lab],
                      "p_H": P[:, 0].round(4), "p_A": P[:, 1].round(4), "p_D": P[:, 2].round(4)}).to_csv(
            os.path.join(args.out, f"{args.match}_{name}.csv"), index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
