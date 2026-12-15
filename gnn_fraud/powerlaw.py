"""Power-law (zeta) diffusion with a learned decay exponent,
from scratch.

The diffusion family in this repo already has four
one-parameter shapes over the propagation powers ``S^k H``:
Poisson (GDC), geometric (PPR), binomial, and negative
binomial. Every one of them decays exponentially in the hop
count k (the NB's polynomial prefactor only softens an
exponential). This module adds the shape none of them can
express, a polynomial decay::

    H^(0)_v = relu(W1 @ x_v + b1)          (MLP encoder, no graph)
    Z_v     = sum_k theta_k(s) (S^k H^(0))_v
    logit   = w_out . Z_v + b_out

    theta_k = (k + 1)^(-s) / sum_{j=0..K} (j + 1)^(-s)

with ``S = D^{-1/2} A D^{-1/2}`` (no self-loops) and the
exponent ``s`` the only learned filter parameter, trained
directly (no reparameterization: the weights are a valid
distribution for every real s, so no constraint is needed).
At ``s = 0`` the filter is exactly the uniform average over
the K + 1 powers; as s grows the mass concentrates on the
shallow hops, and at negative s it tilts toward the deep
hops. The tail is heavy in a way the exponential family is
not: at s = 1 (the harmonic init) theta_k falls like 1 / k,
so the K = 10 term still carries real mass where a geometric
at any decay that matches the shallow terms has long since
vanished.

The gradient in s is closed form. With
``E[ln(j + 1)]`` the theta-weighted mean of ``ln(j + 1)``,

    d theta_k / d s = theta_k * (E[ln(j + 1)] - ln(k + 1)),

which sums to exactly zero, as it must, since the weights
sum to the constant 1 for every s. The learned s is the
finding either way: s rising means the ring's signal is
local and training shortens the walk, s falling toward or
past zero means the deep hops carry as much as the shallow
ones and the exponential family's decay was the wrong shape.

All linear algebra is hand-rolled lists of floats, no numpy,
no torch, like the rest of this repo.
"""

from __future__ import annotations

import copy
import math
import random


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _bce(p: float, y: int) -> float:
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def _norm_weights_no_self(graph) -> list[list[tuple[int, float]]]:
    d = [graph.degree(v) for v in range(graph.n)]
    weights: list[list[tuple[int, float]]] = []
    for v in range(graph.n):
        row = []
        for u in sorted(set(graph.neighbors(v))):
            row.append((u, 1.0 / math.sqrt(d[v] * d[u])))
        weights.append(row)
    return weights


def _apply_S(weights, H, n: int) -> list[list[float]]:
    width = len(H[0])
    out = []
    for v in range(n):
        acc = [0.0] * width
        for u, c in weights[v]:
            hu = H[u]
            for j in range(width):
                acc[j] += c * hu[j]
        out.append(acc)
    return out


def powerlaw_coeffs(s: float, K: int) -> list[float]:
    """Power-law weights for k = 0..K: ``(k + 1)^(-s)``
    normalized to sum to exactly 1 over the K + 1 terms.
    ``s = 0`` is the uniform average; larger s concentrates
    on shallow hops, negative s on deep hops."""
    if K < 0:
        raise ValueError("K must be non-negative")
    raw = [(k + 1) ** (-s) for k in range(K + 1)]
    total = sum(raw)
    return [w / total for w in raw]


def powerlaw_coeffs_grad_s(s: float, K: int) -> list[float]:
    """d theta_k / d s for the weights above:
    ``theta_k * (E_theta[ln(j + 1)] - ln(k + 1))``. The
    entries sum to zero, because the weights sum to the
    constant 1."""
    if K < 0:
        raise ValueError("K must be non-negative")
    coeffs = powerlaw_coeffs(s, K)
    mean_log = sum(c * math.log(k + 1) for k, c in enumerate(coeffs))
    return [c * (mean_log - math.log(k + 1)) for k, c in enumerate(coeffs)]


def diffusion_powers_powerlaw(graph, h0: list[list[float]], K: int):
    """The K + 1 propagation powers [h0, S h0, ..., S^K h0]."""
    if K < 0:
        raise ValueError("K must be non-negative")
    if len(h0) != graph.n:
        raise ValueError("h0 must have one row per node")
    if any(len(row) != len(h0[0]) for row in h0):
        raise ValueError("all hidden rows must share one width")
    weights = _norm_weights_no_self(graph)
    powers = [[list(row) for row in h0]]
    for _ in range(K):
        powers.append(_apply_S(weights, powers[-1], graph.n))
    return powers


def _apply_poly(weights, H, n: int, coeffs: list[float]):
    width = len(H[0])
    out = [[coeffs[0] * x for x in row] for row in H]
    cur = [list(row) for row in H]
    for j in range(1, len(coeffs)):
        cur = _apply_S(weights, cur, n)
        cj = coeffs[j]
        for v in range(n):
            for t in range(width):
                out[v][t] += cj * cur[v][t]
    return out


class PowerLawDiffusion:
    """Power-law diffusion: an MLP encoder, a zeta diffusion
    of order K over the hidden states whose only learned
    filter parameter is the decay exponent s, and a linear
    head. predict matches the other models' interface."""

    def __init__(self, in_dim: int, hidden_dim: int = 16, K: int = 10,
                 lr: float = 0.5, seed: int = 0, s_init: float = 1.0):
        if K < 0:
            raise ValueError("K must be non-negative")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = K
        self.lr = lr
        self.W1 = [[rng.uniform(-scale, scale) for _ in range(in_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        self.s = float(s_init)
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.gs = 0.0
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    def decay_exponent(self) -> float:
        return self.s

    def mean_hops(self) -> float:
        """Mean hop count of the normalized K-term filter,
        sum_k k theta_k(s)."""
        coeffs = powerlaw_coeffs(self.s, self.K)
        return sum(k * c for k, c in enumerate(coeffs))

    def forward(self, graph, targets: list[int]):
        weights = _norm_weights_no_self(graph)
        pre1, h0 = [], []
        for v in range(graph.n):
            x = graph.features[v]
            pre = [sum(w * xi for w, xi in zip(row, x)) + b
                   for row, b in zip(self.W1, self.b1)]
            pre1.append(pre)
            h0.append([q if q > 0.0 else 0.0 for q in pre])
        powers = diffusion_powers_powerlaw(graph, h0, self.K)
        coeffs = powerlaw_coeffs(self.s, self.K)
        z = []
        for v in range(graph.n):
            acc = [0.0] * self.hidden_dim
            for k in range(self.K + 1):
                ck, term = coeffs[k], powers[k][v]
                for j in range(self.hidden_dim):
                    acc[j] += ck * term[j]
            z.append(acc)
        probs: dict[int, float] = {}
        for v in targets:
            logit = sum(w * zj for w, zj in zip(self.w_out, z[v])) + self.b_out
            probs[v] = _sigmoid(logit)
        cache = {"weights": weights, "pre1": pre1, "h0": h0,
                 "powers": powers, "coeffs": coeffs, "z": z,
                 "targets": list(targets)}
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        self.zero_grad()
        probs, cache = self.forward(graph, targets)
        weights, pre1 = cache["weights"], cache["pre1"]
        powers, coeffs, z = cache["powers"], cache["coeffs"], cache["z"]
        B = len(targets)
        wts = {v: (pos_weight if labels[v] == 1 else 1.0) for v in targets}
        loss = sum(wts[v] * _bce(probs[v], labels[v]) for v in targets) / B
        d_z = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            dl = wts[v] * (probs[v] - labels[v]) / B
            if dl == 0.0:
                continue
            for j in range(self.hidden_dim):
                d_z[v][j] = dl * self.w_out[j]
                self.gw_out[j] += dl * z[v][j]
            self.gb_out += dl
        grads_s = powerlaw_coeffs_grad_s(self.s, self.K)
        self.gs = 0.0
        for k in range(self.K + 1):
            if grads_s[k] == 0.0:
                continue
            gsum = 0.0
            for v in range(graph.n):
                dzv = d_z[v]
                if not any(dzv):
                    continue
                tv = powers[k][v]
                for j in range(self.hidden_dim):
                    gsum += dzv[j] * tv[j]
            self.gs += gsum * grads_s[k]
        d_h0 = _apply_poly(weights, d_z, graph.n, coeffs)
        for v in range(graph.n):
            dh = d_h0[v]
            if not any(dh):
                continue
            x = graph.features[v]
            for j in range(self.hidden_dim):
                d_pre = dh[j] * (1.0 if pre1[v][j] > 0.0 else 0.0)
                if d_pre == 0.0:
                    continue
                for kk in range(self.in_dim):
                    self.gW1[j][kk] += d_pre * x[kk]
                self.gb1[j] += d_pre
        for j in range(self.hidden_dim):
            for kk in range(self.in_dim):
                self.W1[j][kk] -= self.lr * self.gW1[j][kk]
            self.b1[j] -= self.lr * self.gb1[j]
            self.w_out[j] -= self.lr * self.gw_out[j]
        self.s -= self.lr * self.gs
        self.b_out -= self.lr * self.gb_out
        return loss

    def state_dict(self):
        return {"W1": copy.deepcopy(self.W1), "b1": copy.deepcopy(self.b1),
                "s": self.s,
                "w_out": copy.deepcopy(self.w_out), "b_out": self.b_out}

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.s = state["s"]
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
