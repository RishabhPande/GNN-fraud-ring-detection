"""Logarithmic diffusion with a learned scale.

The diffusion family in this repo falls exponentially in k
(geometric, binomial, negative binomial), as a power of k
(power-law, inverse square root), rationally in k (harmonic),
or faster in k squared (Gaussian). This module adds the
slowest shape none of them can express, one that falls only
as the inverse log of the hop count::

    H^(0)_v = relu(W1 @ x_v + b1)          (MLP encoder, no graph)
    Z_v     = sum_k theta_k(s) (S^k H^(0))_v
    logit   = w_out . Z_v + b_out

    theta_k = w_k / sum_j w_j,   w_k = 1 / (1 + s * log(1 + k))

with ``S = D^{-1/2} A D^{-1/2}`` (no self-loops) and the scale
``s`` the only learned filter parameter, trained in log space
from s = 1.0 (so s stays positive). At k = 10 and s = 1 the raw
weight is 1 / (1 + log 11), about 0.294 of the head, against
1/11 for harmonic. Against the inverse square root the win
comes later: at k = 100 the log tail is about 0.178 of the
head against about 0.100, because log grows slower than any
power. At s = 0 it is exactly the uniform
average; as s grows the mass concentrates on k = 0, but even a
large s leaves a deep tail, because log(1 + k) grows so slowly.

The gradient in log s is closed form. With
L_k = log(1 + k), d log w_k / d log s = -s L_k / (1 + s L_k)
= -a_k, so

    d theta_k / d log s = theta_k * (E_theta[a] - a_k),

which sums to exactly zero, as it must, since the weights sum
to the constant 1 for every s. The learned s is the finding
either way: s rising means the ring signal is local and
training shortens the walk, s falling means training wants
the widest walk this very heavy tail allows.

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


def logdiff_raw(s: float, K: int) -> list[float]:
    """Unnormalized logarithmic weights ``1 / (1 + s * log(1 + k))``
    for k = 0..K."""
    if K < 0:
        raise ValueError("K must be non-negative")
    if s < 0:
        raise ValueError("s must be non-negative")
    return [1.0 / (1.0 + s * math.log(1.0 + k)) for k in range(K + 1)]


def logdiff_coeffs(s: float, K: int) -> list[float]:
    """Logarithmic weights for k = 0..K, normalized to sum to
    exactly 1. ``s = 0`` is the uniform average; larger s
    concentrates on shallow hops, but slowly."""
    raw = logdiff_raw(s, K)
    total = sum(raw)
    return [w / total for w in raw]


def logdiff_coeffs_grad_log_s(log_s: float, K: int) -> list[float]:
    """d theta_k / d log s: ``theta_k * (E_theta[a] - a_k)`` with
    ``a_k = s * log(1 + k) / (1 + s * log(1 + k))``. The entries
    sum to zero, because the weights sum to the constant 1."""
    if K < 0:
        raise ValueError("K must be non-negative")
    s = math.exp(log_s)
    coeffs = logdiff_coeffs(s, K)
    a = []
    for k in range(K + 1):
        lk = math.log(1.0 + k)
        a.append(s * lk / (1.0 + s * lk) if k else 0.0)
    mean_a = sum(c * ak for c, ak in zip(coeffs, a))
    return [c * (mean_a - ak) for c, ak in zip(coeffs, a)]


def diffusion_powers_logdiff(graph, h0: list[list[float]], K: int):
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


class LogDiffusion:
    """Logarithmic diffusion: an MLP encoder, a logarithmic
    diffusion of order K over the hidden states whose only
    learned filter parameter is the scale s (trained in log
    space), and a linear head. predict matches the other
    models' interface."""

    def __init__(self, in_dim: int, hidden_dim: int = 16, K: int = 10,
                 lr: float = 0.5, seed: int = 0, s_init: float = 1.0):
        if K < 0:
            raise ValueError("K must be non-negative")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if s_init <= 0:
            raise ValueError("s_init must be positive")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = K
        self.lr = lr
        self.W1 = [[rng.uniform(-scale, scale) for _ in range(in_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        self.log_s = math.log(float(s_init))
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.glog_s = 0.0
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    def scale(self) -> float:
        return math.exp(self.log_s)

    def mean_hops(self) -> float:
        coeffs = logdiff_coeffs(self.scale(), self.K)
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
        powers = diffusion_powers_logdiff(graph, h0, self.K)
        coeffs = logdiff_coeffs(self.scale(), self.K)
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
        grads = logdiff_coeffs_grad_log_s(self.log_s, self.K)
        self.glog_s = 0.0
        for k in range(self.K + 1):
            if grads[k] == 0.0:
                continue
            gsum = 0.0
            for v in range(graph.n):
                dzv = d_z[v]
                if not any(dzv):
                    continue
                tv = powers[k][v]
                for j in range(self.hidden_dim):
                    gsum += dzv[j] * tv[j]
            self.glog_s += gsum * grads[k]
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
        self.log_s -= self.lr * self.glog_s
        self.b_out -= self.lr * self.gb_out
        return loss

    def state_dict(self):
        return {"W1": copy.deepcopy(self.W1), "b1": copy.deepcopy(self.b1),
                "log_s": self.log_s,
                "w_out": copy.deepcopy(self.w_out), "b_out": self.b_out}

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.log_s = state["log_s"]
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
