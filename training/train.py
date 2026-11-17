"""Train one network of the ensemble on external data only (Sportec + SoccerTrack v2).

    python training/train.py weights/aux_s0.pt     --seed 0
    python training/train.py weights/carrier_s0.pt --seed 0 --carrier 0.3

The submitted ensemble is aux_s0..s4 and carrier_s0..s4 (seeds 0-4). Needs the external datasets (see
external.py for the folders). Training on GPU is not bit-identical between runs, which is why the trained
weights are published; run.py only needs them.

Recipe
- Train: Sportec J03WMX, J03WN1, J03WOH, J03WOY, J03WPY + SoccerTrack 118575-118578, each with 6 noise
  draws (seeds 0-5, RANGES_LIT). Development (checkpoint selection): Sportec J03WQQ, J03WR9 + SoccerTrack
  117092, 117093, noise draws 100-103 (RANGES_LIT / RANGES_SC alternately).
- Loss: class-weighted cross-entropy on H/A/D (ignore X)
  + 0.3 x auxiliary ball task: true ball position now, +0.5 s and +1 s (Smooth L1, only where it exists)
  [+ 0.3 x per-player "carries the ball" target with --carrier 0.3: nearest player of the owning team to
  the true ball, within 1.5 m].
- Augmentation: swap the two teams (and H/A) with probability 0.5.
- AdamW lr 2e-3, weight decay 1e-3, cosine schedule, 30 epochs, batches of 12 windows of 1024 samples
  (~205 s), early stopping after 10 epochs without improving the development loss; the best epoch is kept.
"""

import argparse
import itertools
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
import external as EX  # noqa: E402
import noise as NO  # noqa: E402
from possession import features as FT  # noqa: E402
from possession import model as MD  # noqa: E402

TRAIN = [("sportec", m) for m in ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY"]] + \
        [("soccertrack", m) for m in ["118575", "118576", "118577", "118578"]]
DEV = [("sportec", "J03WQQ"), ("sportec", "J03WR9"), ("soccertrack", "117092"), ("soccertrack", "117093")]
SEEDS_TRAIN = tuple(range(6))
SEEDS_DEV = (100, 101, 102, 103)
HORIZONS = (0, 12, 25)      # frames: now, +0.5 s, +1 s
AUX = 0.3
PATIENCE = 10
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_CASES = {}


def _case(source, m):
    if (source, m) not in _CASES:
        _CASES[(source, m)] = EX.case(source, m)
    return _CASES[(source, m)]


def ball_target(c, idx):
    """True ball now/+0.5 s/+1 s, oriented to team 0's attack, in tens of metres."""
    L, W = c["pitch"]
    sg0 = FT.attack_sign(c["players"], c["team"], c["halves"], L)
    b = c["ball3"][:, :2].astype(np.float32)
    N = len(b)
    out = []
    for h in HORIZONS:
        j = np.clip(idx + h, 0, N - 1)
        out += [(b[j, 0] - L / 2) * sg0[idx] / 10, (b[j, 1] - W / 2) / 10]
    Y = np.stack(out, 1).astype(np.float32)
    ok = np.isfinite(Y).all(1)
    return np.nan_to_num(Y), ok


def carrier_target(c, idx, dmax=1.5):
    """(T, 2, SMAX): 1 for the owning team's player nearest to the true ball (<= dmax m)."""
    bl = c["ball3"][idx, :2].astype(np.float32)
    pl = c["players"][idx].astype(np.float32)
    y = c["truth"][idx]
    out = np.zeros((len(idx), 2, FT.SMAX), np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for k in (0, 1):
            sl = np.flatnonzero(c["team"] == k)[:FT.SMAX]
            dd = np.linalg.norm(pl[:, sl] - bl[:, None, :], axis=2)
            dd = np.where(np.isfinite(dd), dd, np.inf)
            j = dd.argmin(1)
            ok = (y == k) & (dd[np.arange(len(idx)), j] <= dmax)
            out[np.flatnonzero(ok), k, j[ok]] = 1.0
    return out


def load(matches, seeds, family, carrier):
    out = []
    for (source, m), s in itertools.product(matches, seeds):
        c = _case(source, m)
        x = NO.degrade_case(c, family, s)
        X, M, G, idx = FT.player_features(x["ball"], x["players"], x["team"], x["halves"], x["pitch"])
        d = dict(X=X, M=M, G=G, y=c["truth"][idx])
        d["yb"], d["yb_ok"] = ball_target(c, idx)
        if carrier > 0:
            d["yj"] = carrier_target(c, idx)
        out.append(d)
    return out


def stats(tr):
    xs = np.concatenate([d["X"][d["M"]].astype(np.float32) for d in tr])
    gs = np.concatenate([d["G"] for d in tr])
    return (xs.mean(0), xs.std(0) + 1e-6, gs.mean(0), gs.std(0) + 1e-6)


def tensors(d, st, a=0, b=None, swap=False):
    mx, sx, mg, sg = st
    X = (d["X"][a:b].astype(np.float32) - mx) / sx
    M = d["M"][a:b]
    G = (d["G"][a:b] - mg) / sg
    if swap:
        X, M = X[:, ::-1], M[:, ::-1]
    X = np.where(M[..., None], X, 0.0).astype(np.float32)
    return (torch.tensor(np.ascontiguousarray(X), device=DEVICE), torch.tensor(np.ascontiguousarray(M), device=DEVICE),
            torch.tensor(G.astype(np.float32), device=DEVICE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--carrier", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--length", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    t0 = time.time()
    tr = load(TRAIN, SEEDS_TRAIN, "lit", a.carrier)
    dv = load(DEV, SEEDS_DEV, "dev", 0.0)
    st = stats(tr)
    print(f"data ready in {time.time() - t0:.0f} s", flush=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    nout = 3 + 2 * len(HORIZONS)               # 3 classes + (x, y) of the ball at each horizon
    kw = {"c": 64, "hj": 64, "nf": dv[0]["X"].shape[-1], "nout": nout, **({"carrier": True} if a.carrier > 0 else {})}
    net = MD.SetTCN(dv[0]["G"].shape[1], **kw).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    ys = np.concatenate([d["y"] for d in tr])
    cnt = np.bincount(ys[ys < 3], minlength=3).astype(float)
    w = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32, device=DEVICE)
    lossf = nn.CrossEntropyLoss(weight=w, ignore_index=3)
    steps = sum(len(d["y"]) for d in tr) // (a.batch * a.length) * 2
    best = (np.inf, None, -1)
    for ep in range(a.epochs):
        net.train()
        tot = 0.0
        for _ in range(steps):
            Xs, Ms, Gs, Ys, YBs, OKs, YJs = [], [], [], [], [], [], []
            for _ in range(a.batch):
                d = tr[rng.integers(len(tr))]
                s = int(rng.integers(0, max(1, len(d["y"]) - a.length)))
                sw = rng.random() < 0.5
                X, M, G = tensors(d, st, s, s + a.length, sw)
                y = d["y"][s:s + a.length]
                if sw:
                    y = np.where(y == 0, 1, np.where(y == 1, 0, y))
                Xs.append(X); Ms.append(M); Gs.append(G); Ys.append(torch.tensor(y.astype(np.int64), device=DEVICE))
                yb = d["yb"][s:s + a.length].copy()
                if sw:
                    yb[:, 0::2] *= -1
                YBs.append(torch.tensor(yb, device=DEVICE)); OKs.append(torch.tensor(d["yb_ok"][s:s + a.length], device=DEVICE))
                if a.carrier > 0:
                    yj = d["yj"][s:s + a.length]
                    if sw:
                        yj = yj[:, ::-1]
                    YJs.append(torch.tensor(np.ascontiguousarray(yj), device=DEVICE))
            out = net(torch.stack(Xs), torch.stack(Ms), torch.stack(Gs))
            loss = lossf(out[:, :3], torch.stack(Ys))
            pb = out[:, 3:nout].transpose(1, 2)
            okm = torch.stack(OKs).unsqueeze(-1).float()
            la = (nn.functional.smooth_l1_loss(pb, torch.stack(YBs), reduction="none") * okm).sum() / okm.sum().clamp(min=1) / (nout - 3)
            loss = loss + AUX * la
            if a.carrier > 0:
                mj = torch.stack(Ms).float()
                lj = nn.functional.binary_cross_entropy_with_logits(net.carrier_logits, torch.stack(YJs), reduction="none",
                                                                    pos_weight=torch.tensor(5.0, device=DEVICE))
                loss = loss + a.carrier * (lj * mj).sum() / mj.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        net.eval()
        with torch.no_grad():
            dl, n = 0.0, 0
            for d in dv:
                X, M, G = tensors(d, st)

                def fn(p, q):
                    return net(X[None, p:q], M[None, p:q], G[None, p:q])[0, :3].T.float().cpu().numpy()
                lo = torch.tensor(MD.sliding_windows(fn, len(X))[None].transpose(0, 2, 1), device=DEVICE)
                dl += lossf(lo, torch.tensor(d["y"].astype(np.int64)[None], device=DEVICE)).item() * len(d["y"])
                n += len(d["y"])
            dl /= n
        if dl < best[0]:
            best = (dl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, ep)
        print(f"epoch {ep:2d}  train loss {tot / steps:.4f}  dev loss {dl:.4f}", flush=True)
        if PATIENCE and ep - best[2] >= PATIENCE:
            break
    torch.save({"state": best[1], "st": st, "kw": kw}, a.out)
    print(f"best epoch {best[2]} (dev loss {best[0]:.4f}) -> {a.out} · {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
