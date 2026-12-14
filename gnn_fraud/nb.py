"""Negative-binomial diffusion with a learned success
probability, from scratch.

The diffusion family in this repo already has three one-parameter
shapes over the propagation powers ``S^k H``: Poisson (GDC),
geometric (PPR), and binomial. This module adds the fourth
classical count shape, the negative binomial::

    H^(0)_v = relu(W1 @ x_v + b1)          (MLP encoder, no graph)
    Z_v     = sum_k theta_k(p) (S^k H^(0))_v
    logit   = w_out . Z_v + b_out

    theta_k = C(r + k - 1, k) p^r (1 - p)^k,   k = 0..K - 1
    theta_K = 1 - sum_{k < K} theta_k          (truncated tail)

with ``S = D^{-1/2} A D^{-1/2}`` (no self-loops), shape ``r``
fixed at 2, and the truncated tail mass carried on the last
term (the PPR diffusion's convention), so the weights sum to
exactly 1. The negative binomial counts the failures before
the r-th success. Against the geometric at the same per-hop
decay ``1 - p``, its coefficients carry a polynomial
prefactor - ``theta_k / geo_k`` grows like ``k + 1`` at
r = 2 - so mass shifts systematically toward longer hops:
the mean hop count is ``r (1 - p) / p``, r times the
geometric's at the same p. That is the one thing this shape
expresses that the repo's geometric cannot at the same
decay rate: the same decay, a longer reach, because the
prefactor keeps the deep terms alive instead of letting
the pure exponential kill them.

The success probability ``p`` is the only learned filter
parameter, trained in logit space (``p = sigmoid(a)``, init
p 0.4, mean hop count ``r (1 - p) / p = 3.0`` at init). Its
gradient is closed form: for k < K,
``d theta_k / d logit_p = theta_k (r (1 - p) - k p)``, and the
tail term's gradient is the negative sum of the others, since
the weights always sum to 1. ``r = 1`` is exactly the
geometric (PPR without its own tail convention aside), pinned
in the tests through the coefficient function.

``p`` near 1 degrades to an MLP on raw features (all mass at
k = 0 in the limit), and ``K = 0`` does the same exactly.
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


def nb_coeffs(p: float, K: int, r: int = 2) -> list[float]:
    """Negative-binomial weights for k = 0..K: the raw
    ``C(r + k - 1, k) p^r (1 - p)^k`` for k < K, with the
    remaining tail mass on k = K, so they sum to exactly 1.
    Computed by the recurrence
    ``theta_{k+1} = theta_k * (r + k) / (k + 1) * (1 - p)``."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if K < 0:
        raise ValueError("K must be non-negative")
    if r <= 0:
        raise ValueError("r must be positive")
    if K == 0:
        return [1.0]
    raw = [p ** r]
    for k in range(K - 1):
        raw.append(raw[-1] * (r + k) / (k + 1) * (1.0 - p))
    tail = 1.0 - sum(raw)
    return raw + [tail]


def nb_coeffs_grad_logit(p: float, K: int, r: int = 2) -> list[float]:
    """d theta_k / d logit_p for the weights above. For k < K
    the closed form is ``theta_k (r (1 - p) - k p)``; the tail
    term's gradient is the negative sum of the rest, because
    the weights sum to the constant 1."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if K < 0:
        raise ValueError("K must be non-negative")
    if r <= 0:
        raise ValueError("r must be positive")
    coeffs = nb_coeffs(p, K, r)
    grads = [coeffs[k] * (r * (1.0 - p) - k * p) for k in range(K)]
    grads.append(-sum(grads))
    return grads


def diffusion_powers_nb(graph, h0: list[list[float]], K: int):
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


class NBDiffusion:
    """Negative-binomial diffusion: an MLP encoder, an NB
    diffusion of order K over the hidden states whose only
    learned filter parameter is the success probability p
    (shape r fixed), and a linear head. predict matches the
    other models' interface."""

    def __init__(self, in_dim: int, hidden_dim: int = 16, K: int = 10,
                 lr: float = 0.5, seed: int = 0, p_init: float = 0.4,
                 r: int = 2):
        if K < 0:
            raise ValueError("K must be non-negative")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 < p_init < 1.0:
            raise ValueError("p_init must be in (0, 1)")
        if r <= 0:
            raise ValueError("r must be positive")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = K
        self.lr = lr
        self.r = r
        self.W1 = [[rng.uniform(-scale, scale) for _ in range(in_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        self.logit_p = math.log(p_init / (1.0 - p_init))
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.glogit_p = 0.0
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    def success_probability(self) -> float:
        return _sigmoid(self.logit_p)

    def mean_hops(self) -> float:
        """Mean hop count of the untruncated NB shape,
        r (1 - p) / p. The truncated tail shifts the realized
        mean of the K-term filter slightly upward."""
        p = self.success_probability()
        return self.r * (1.0 - p) / p

    def forward(self, graph, targets: list[int]):
        weights = _norm_weights_no_self(graph)
        pre1, h0 = [], []
        for v in range(graph.n):
            x = graph.features[v]
            pre = [sum(w * xi for w, xi in zip(row, x)) + b
                   for row, b in zip(self.W1, self.b1)]
            pre1.append(pre)
            h0.append([q if q > 0.0 else 0.0 for q in pre])
        powers = diffusion_powers_nb(graph, h0, self.K)
        coeffs = nb_coeffs(self.success_probability(), self.K, self.r)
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
        p = self.success_probability()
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
        grads_logit = nb_coeffs_grad_logit(p, self.K, self.r)
        self.glogit_p = 0.0
        for k in range(self.K + 1):
            if grads_logit[k] == 0.0:
                continue
            gsum = 0.0
            for v in range(graph.n):
                dzv = d_z[v]
                if not any(dzv):
                    continue
                tv = powers[k][v]
                for j in range(self.hidden_dim):
                    gsum += dzv[j] * tv[j]
            self.glogit_p += gsum * grads_logit[k]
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
        self.logit_p -= self.lr * self.glogit_p
        self.b_out -= self.lr * self.gb_out
        return loss

    def state_dict(self):
        return {"W1": copy.deepcopy(self.W1), "b1": copy.deepcopy(self.b1),
                "logit_p": self.logit_p,
                "w_out": copy.deepcopy(self.w_out), "b_out": self.b_out}

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.logit_p = state["logit_p"]
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
