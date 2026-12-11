"""Katz diffusion with a learned attenuation (Katz, 1953),
from scratch.

The diffusion family in this repo normalizes its weights in
three different ways. GDC's heat kernel and the PPR diffusion
both make their coefficients sum to exactly 1, so the diffused
state is a weighted *average* of the propagation powers. Katz
does not normalize at all::

    H^(0)_v = relu(W1 @ x_v + b1)          (MLP encoder, no graph)
    Z_v     = sum_k beta^k (S^k H^(0))_v
    logit   = w_out . Z_v + b_out

with ``S = D^{-1/2} A D^{-1/2}`` (no self-loops). The truncated
sum is the resolvent ``(I - beta S)^{-1}`` cut at K: a walk of
length k contributes, discounted by beta^k, with no restart and
no renormalization, so the total coefficient mass is
``(1 - beta^{K+1}) / (1 - beta)``, which exceeds 1 whenever
beta > 0. A node wired into a dense pocket therefore gets a
*larger* diffused state than an isolated node with the same
features, not just a differently mixed one: the count signal
that sum aggregation carries in GIN and GraphConv enters here
through the filter's mass instead of through an aggregator.

That attenuation is the only learned filter parameter, trained
in logit space (``beta = sigmoid(a)``, init beta 0.8, and the
constructor rejects a starting beta outside (0, 1), where the
resolvent series would not converge for a normalized S whose
spectral radius is at most 1), so beta stays inside (0, 1) at
any step size. Its gradient is closed form through each
coefficient: ``d beta^k / d beta = k beta^{k-1}``.

``beta`` near 0 degrades to an MLP on raw features (all mass
at k = 0 in the limit), and ``K = 0`` does the same exactly.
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


def katz_coeffs(beta: float, K: int) -> list[float]:
    """Katz weights beta^k for k = 0..K. They are deliberately
    NOT normalized: the sum is (1 - beta^(K+1)) / (1 - beta)."""
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must be in (0, 1)")
    if K < 0:
        raise ValueError("K must be non-negative")
    return [beta ** k for k in range(K + 1)]


def katz_coeffs_grad_beta(beta: float, K: int) -> list[float]:
    """d beta^k / d beta for k = 0..K (the k = 0 term is 0)."""
    if not 0.0 < beta < 1.0:
        raise ValueError("beta must be in (0, 1)")
    if K < 0:
        raise ValueError("K must be non-negative")
    return [0.0] + [k * beta ** (k - 1) for k in range(1, K + 1)]


def diffusion_powers_katz(graph, h0: list[list[float]], K: int):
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


class KatzDiffusion:
    """Katz diffusion: an MLP encoder, an unnormalized Katz
    diffusion of order K over the hidden states whose only
    learned filter parameter is the attenuation beta, and a
    linear head. predict matches the other models' interface.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 16, K: int = 10,
                 lr: float = 0.5, seed: int = 0, beta_init: float = 0.8):
        if K < 0:
            raise ValueError("K must be non-negative")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 < beta_init < 1.0:
            raise ValueError("beta_init must be in (0, 1)")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = K
        self.lr = lr
        self.W1 = [[rng.uniform(-scale, scale) for _ in range(in_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        self.logit_beta = math.log(beta_init / (1.0 - beta_init))
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.glogit_beta = 0.0
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    def attenuation_beta(self) -> float:
        """The current attenuation beta, sigmoid of the learned
        logit, so it stays inside (0, 1) at any step size."""
        return _sigmoid(self.logit_beta)

    def forward(self, graph, targets: list[int]):
        weights = _norm_weights_no_self(graph)
        pre1, h0 = [], []
        for v in range(graph.n):
            x = graph.features[v]
            pre = [sum(w * xi for w, xi in zip(row, x)) + b
                   for row, b in zip(self.W1, self.b1)]
            pre1.append(pre)
            h0.append([p if p > 0.0 else 0.0 for p in pre])
        powers = diffusion_powers_katz(graph, h0, self.K)
        coeffs = katz_coeffs(self.attenuation_beta(), self.K)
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
        """One SGD step. Returns mean weighted BCE. lr=0.0
        accumulates gradients without moving weights, which the
        numeric gradient check relies on."""
        self.zero_grad()
        probs, cache = self.forward(graph, targets)
        weights, pre1 = cache["weights"], cache["pre1"]
        powers, coeffs, z = cache["powers"], cache["coeffs"], cache["z"]
        beta = self.attenuation_beta()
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
        grads_beta = katz_coeffs_grad_beta(beta, self.K)
        dbeta_dlogit = beta * (1.0 - beta)
        self.glogit_beta = 0.0
        for k in range(self.K + 1):
            if grads_beta[k] == 0.0:
                continue
            gsum = 0.0
            for v in range(graph.n):
                dzv = d_z[v]
                if not any(dzv):
                    continue
                tv = powers[k][v]
                for j in range(self.hidden_dim):
                    gsum += dzv[j] * tv[j]
            self.glogit_beta += gsum * grads_beta[k] * dbeta_dlogit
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
        self.logit_beta -= self.lr * self.glogit_beta
        self.b_out -= self.lr * self.gb_out
        return loss

    def state_dict(self):
        return {"W1": copy.deepcopy(self.W1), "b1": copy.deepcopy(self.b1),
                "logit_beta": self.logit_beta,
                "w_out": copy.deepcopy(self.w_out), "b_out": self.b_out}

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.logit_beta = state["logit_beta"]
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
