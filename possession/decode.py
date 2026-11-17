"""From per-frame probabilities to labels: 3-state Viterbi (H, A, D) with switching costs.

Cost of a path = sum over frames of -log p(state) + COST_HA for every H<->A change + COST_D for every entry
into or exit from D. A change survives only if the evidence for it lasts long enough to pay its cost, so
frame-level flicker (each flicker would be a spurious possession under spellF1) disappears.
"""

import numpy as np

H, A, D, X = 0, 1, 2, 3


def viterbi(P, segments, cost_ha=16.0, cost_d=16.0, eps=1e-4):
    """P (N, 3) probabilities; segments [(lo, hi), ...] decoded independently. Frames outside are X."""
    N = len(P)
    lab = np.full(N, X, np.int8)
    T = np.array([[0.0, cost_ha, cost_d],
                  [cost_ha, 0.0, cost_d],
                  [cost_d, cost_d, 0.0]])
    E = -np.log(np.clip(P, eps, 1.0))
    for lo, hi in segments:
        e = E[lo:hi]
        n = len(e)
        back = np.zeros((n, 3), np.int8)
        acc = e[0].copy()
        for t in range(1, n):
            cand = acc[:, None] + T
            back[t] = cand.argmin(0)
            acc = cand.min(0) + e[t]
        s = np.empty(n, np.int8)
        s[-1] = int(acc.argmin())
        for t in range(n - 1, 0, -1):
            s[t - 1] = back[t, s[t]]
        lab[lo:hi] = s
    return lab
