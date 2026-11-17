"""Per-player set network + bidirectional TCN that outputs p(H, A, D) at 5 Hz (inspired by Kim et al. 2023
for the set part and Borghesi et al. 2023 for the temporal part).

    phi: shared MLP 13 -> 64 -> 64 applied to every player
    per team: masked mean and max over its players            -> 4 x 64
    + 11 match-level features                                    -> 1x1 conv to 64 channels
    6 residual blocks, kernel 5, dilations 1..32 (+-25 s of context), GroupNorm, GELU, dropout 0.2
    1x1 conv -> logits (H, A, D) [+ auxiliary outputs used only during training]
"""

import numpy as np
import torch
import torch.nn as nn

from possession import features as FT

WINDOW = 1024     # samples per inference window (same length as in training: GroupNorm depends on it)
OVERLAP = 256     # margin discarded at each side of a window


class Block(nn.Module):
    def __init__(self, c, k, dil, drop):
        super().__init__()
        pad = (k - 1) // 2 * dil
        self.net = nn.Sequential(nn.Conv1d(c, c, k, padding=pad, dilation=dil), nn.GELU(), nn.Dropout(drop),
                                 nn.Conv1d(c, c, 1))
        self.norm = nn.GroupNorm(1, c)

    def forward(self, x):
        return x + self.net(self.norm(x))


class SetTCN(nn.Module):
    def __init__(self, ng, c=64, hj=64, dils=(1, 2, 4, 8, 16, 32), k=5, drop=0.2, nout=3, nf=13, carrier=False):
        super().__init__()
        # carrier: per-player "carries the ball" logit, an auxiliary training target stored in
        # self.carrier_logits by forward(); unused at inference
        self.carrier = nn.Linear(hj, 1) if carrier else None
        self.carrier_logits = None
        self.phi = nn.Sequential(nn.Linear(nf, hj), nn.GELU(), nn.Linear(hj, hj), nn.GELU())
        self.inp = nn.Conv1d(4 * hj + ng, c, 1)
        self.blocks = nn.Sequential(*[Block(c, k, d, drop) for d in dils])
        self.out = nn.Conv1d(c, nout, 1)

    def forward(self, X, M, G):
        # X (B, T, 2, S, NF), M (B, T, 2, S), G (B, T, NG)
        h = self.phi(X)
        if self.carrier is not None:
            self.carrier_logits = self.carrier(h).squeeze(-1)
        m = M.unsqueeze(-1).float()
        mean = (h * m).sum(3) / m.sum(3).clamp(min=1)
        mx = torch.where(m.bool(), h, torch.full_like(h, -1e4)).max(3).values
        mx = torch.where(m.sum(3) > 0, mx, torch.zeros_like(mx))
        z = torch.cat([mean[:, :, 0], mx[:, :, 0], mean[:, :, 1], mx[:, :, 1], G], -1)
        return self.out(self.blocks(self.inp(z.transpose(1, 2))))


def sliding_windows(fn, T, window=WINDOW, overlap=OVERLAP):
    """Apply fn(a, b) -> logits (b - a, C) on windows of `window` samples and keep their centres."""
    if T <= window:
        return fn(0, T)
    step = window - 2 * overlap
    out = None
    a = 0
    while True:
        b = min(T, a + window)
        a = max(0, b - window)
        lo = fn(a, b)
        if out is None:
            out = np.zeros((T, lo.shape[1]), np.float32)
        c0 = 0 if a == 0 else overlap
        c1 = (b - a) if b == T else (b - a - overlap)
        out[a + c0:a + c1] = lo[c0:c1]
        if b == T:
            break
        a = a + step
    return out


def to_25hz(P, idx, N):
    """Probabilities sampled at idx -> every frame (linear interpolation)."""
    out = np.empty((N, P.shape[1]), np.float32)
    f = np.arange(N)
    for c in range(P.shape[1]):
        out[:, c] = np.interp(f, idx, P[:, c])
    return out / out.sum(1, keepdims=True)


class Network:
    """One trained network (weights/*.pt): {"state": weights, "st": normalisation statistics, "kw": SetTCN
    arguments}."""

    def __init__(self, path, device="cpu"):
        self.ck = torch.load(path, weights_only=False, map_location="cpu")
        self.device = device

    def _net(self, ng):
        net = SetTCN(ng, **self.ck["kw"])
        net.load_state_dict(self.ck["state"])
        return net.to(self.device).eval()

    @torch.no_grad()
    def probabilities(self, X, M, G):
        mx, sx, mg, sg = self.ck["st"]
        net = self._net(G.shape[1])
        Xn = np.where(M[..., None], (X.astype(np.float32) - mx) / sx, 0.0).astype(np.float32)
        Gn = ((G - mg) / sg).astype(np.float32)
        dev = self.device

        def fn(a, b):
            return net(torch.tensor(Xn[None, a:b], device=dev), torch.tensor(M[None, a:b], device=dev),
                       torch.tensor(Gn[None, a:b], device=dev))[0, :3].T.float().cpu().numpy()
        lo = sliding_windows(fn, len(Xn))
        e = np.exp(lo - lo.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict(self, ball, players, team, halves, pitch):
        """p(H, A, D) for every frame (N, 3)."""
        X, M, G, idx = FT.player_features(ball, players, team, halves, pitch)
        return to_25hz(self.probabilities(X, M, G), idx, len(players))


def combine(Ps):
    """Normalised geometric mean of the probabilities of several networks (equal weights)."""
    w = np.ones(len(Ps)) / len(Ps)
    L = sum(wi * np.log(np.clip(P, 1e-6, 1)) for wi, P in zip(w, Ps))
    E = np.exp(L - L.max(1, keepdims=True))
    return (E / E.sum(1, keepdims=True)).astype(np.float32)
