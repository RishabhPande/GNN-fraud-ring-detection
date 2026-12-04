"""Adaptive Channel Mixing GCN (ACM-GCN, Luan et al., 2022),
from scratch, in a simplified filter form.

Most propagation models in this repo commit to one channel.
SGC, GCN and S2GC keep only the low-pass channel, the neighbour
mix ``S_hat H``. FAGCN adds a high-pass channel, the disagreement
``H - S_hat H``, but mixes the two with one scalar pair shared by
every node and every step. ACM starts from the observation that
different nodes need different mixes: a ring member buried in a
dense pocket wants the low-pass mix, a bridge account whose
neighbours disagree with it wants the high-pass channel, and a
node whose own profile is the signal wants the identity channel
left alone. So ACM keeps three channels and mixes them per node::

    H^(0)_v = relu(W1 @ x_v + b1)              (MLP encoder)
    low_v    = (S_hat H)_v
    high_v   = H_v - low_v
    alpha_v  = softmax(M @ H_v + b_m)          (3 mixing weights)
    H'_v     = alpha_low * low_v + alpha_high * high_v
               + alpha_id * H_v
    logit    = w_out . H'_v + b_out            (after 2 such steps)

    S_hat = D_hat^{-1/2} (A + I) D_hat^{-1/2}

the self-looped symmetric normalization the GCN family uses, so
the operator is symmetric and its backward pass is itself.

Two identities pin the design down. If the mixing weights were
(1, 0, 0) for every node, the filter is exactly the low-pass
propagation SGC uses. If they were (0, 0, 1), the filter is the
identity and the model degrades to the feature-only MLP. Training
chooses where each node sits between those extremes, and
``channel_weights(graph, v)`` reads a node's learned mix back.

The mixing logits are computed from the node's own pre-step
state, which is also the honest limitation, stated the way the
FiLM result in this repo states it: on camouflaged profiles the
per-node mix has little to grab, so the mixes may move together
rather than separate. The mechanism is still the right unit for
graphs where some nodes are homophilic and others are not.

All linear algebra is hand-rolled lists of floats, no numpy,
no torch.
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


def _norm_weights_self_loop(graph) -> list[list[tuple[int, float]]]:
    d = [graph.degree(v) + 1 for v in range(graph.n)]
    weights: list[list[tuple[int, float]]] = []
    for v in range(graph.n):
        row = [(v, 1.0 / d[v])]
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


def _softmax3(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def channel_mix(h_v, low_v, alpha):
    """One node's mixed state: ``alpha_low * low + alpha_high *
    (h - low) + alpha_id * h``. Pure helper, used by the model
    and pinned directly in the tests."""
    if len(alpha) != 3:
        raise ValueError("alpha must have three channel weights")
    out = []
    for hv, lv in zip(h_v, low_v):
        high = hv - lv
        out.append(alpha[0] * lv + alpha[1] * high + alpha[2] * hv)
    return out


def mix_channels(graph, H, M, b_m, weights=None):
    """Apply one ACM mixing step to every node. Returns
    ``(H_new, alphas, lows)`` where ``alphas[v]`` is node v's
    ``[low, high, identity]`` mixing weights for this step."""
    if len(H) != graph.n:
        raise ValueError("H must have one row per node")
    if len(M) != 3 or any(len(row) != len(H[0]) for row in M):
        raise ValueError("M must be 3 by hidden width")
    if weights is None:
        weights = _norm_weights_self_loop(graph)
    lows = _apply_S(weights, H, graph.n)
    alphas = []
    out = []
    for v in range(graph.n):
        logits = [
            sum(mk * hk for mk, hk in zip(M[c], H[v])) + b_m[c]
            for c in range(3)
        ]
        alpha = _softmax3(logits)
        alphas.append(alpha)
        out.append(channel_mix(H[v], lows[v], alpha))
    return out, alphas, lows


class ACMGCN:
    """ACM-GCN: an MLP encoder, ``steps`` adaptive channel
    mixing steps (each with its own mixing matrix), and a
    linear head. ``predict`` matches the other models'
    interface, so the shared training protocol applies."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        steps: int = 2,
        lr: float = 0.5,
        seed: int = 0,
    ):
        if steps <= 0:
            raise ValueError("steps must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.steps = steps
        self.lr = lr
        self.W1 = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(hidden_dim)
        ]
        self.b1 = [0.0] * hidden_dim
        # Mixing matrices start at zero, so every node starts
        # from the uniform mix (1/3, 1/3, 1/3) and training
        # moves each node away from it only as far as the
        # gradient asks.
        self.M = [[[0.0] * hidden_dim for _ in range(3)]
                  for _ in range(steps)]
        self.b_m = [[0.0] * 3 for _ in range(steps)]
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.gM = [[[0.0] * self.hidden_dim for _ in range(3)]
                   for _ in range(self.steps)]
        self.gb_m = [[0.0] * 3 for _ in range(self.steps)]
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    # -- forward ----------------------------------------------------------

    def forward(self, graph, targets: list[int]):
        weights = _norm_weights_self_loop(graph)
        pre1 = []
        H = []
        for v in range(graph.n):
            x = graph.features[v]
            pre = [
                sum(w * xi for w, xi in zip(row, x)) + b
                for row, b in zip(self.W1, self.b1)
            ]
            pre1.append(pre)
            H.append([p if p > 0.0 else 0.0 for p in pre])
        step_cache = []
        for s in range(self.steps):
            H_new, alphas, lows = mix_channels(
                graph, H, self.M[s], self.b_m[s], weights=weights)
            step_cache.append({"H_in": H, "alphas": alphas, "lows": lows})
            H = H_new
        probs: dict[int, float] = {}
        for v in targets:
            logit = (sum(w * zj for w, zj in zip(self.w_out, H[v]))
                     + self.b_out)
            probs[v] = _sigmoid(logit)
        cache = {
            "weights": weights,
            "pre1": pre1,
            "steps": step_cache,
            "H_final": H,
            "targets": list(targets),
        }
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    def channel_weights(self, graph, v: int):
        """The per-step ``[low, high, identity]`` mixing weights
        node ``v`` uses, as a list with one entry per step. This
        is the model's own readout of how homophilic it treats
        the node: weight on low means listen to the neighbours,
        on high means listen to the disagreement, on identity
        means trust the node's own state."""
        if not (0 <= v < graph.n):
            raise IndexError(f"node id out of range: {v}")
        _, cache = self.forward(graph, [v])
        return [list(step["alphas"][v]) for step in cache["steps"]]

    # -- training step -----------------------------------------------------

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        self.zero_grad()
        probs, cache = self.forward(graph, targets)
        weights = cache["weights"]
        pre1 = cache["pre1"]
        H_final = cache["H_final"]

        B = len(targets)
        wts = {v: (pos_weight if labels[v] == 1 else 1.0)
               for v in targets}
        loss = sum(wts[v] * _bce(probs[v], labels[v])
                   for v in targets) / B

        d_H = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            dl = wts[v] * (probs[v] - labels[v]) / B
            if dl == 0.0:
                continue
            for j in range(self.hidden_dim):
                d_H[v][j] = dl * self.w_out[j]
                self.gw_out[j] += dl * H_final[v][j]
            self.gb_out += dl

        # Backward through the mixing steps, in reverse.
        for s in reversed(range(self.steps)):
            step = cache["steps"][s]
            H_in = step["H_in"]
            alphas = step["alphas"]
            lows = step["lows"]
            d_low = [[0.0] * self.hidden_dim for _ in range(graph.n)]
            d_H_in = [[0.0] * self.hidden_dim for _ in range(graph.n)]
            for v in range(graph.n):
                d_out = d_H[v]
                if not any(d_out):
                    continue
                a = alphas[v]
                hv = H_in[v]
                lv = lows[v]
                # d alpha_c = d_out . branch_c
                d_alpha = [0.0, 0.0, 0.0]
                branches = (
                    lv,
                    [hv[j] - lv[j] for j in range(self.hidden_dim)],
                    hv,
                )
                for c in range(3):
                    d_alpha[c] = sum(
                        d_out[j] * branches[c][j]
                        for j in range(self.hidden_dim))
                    for j in range(self.hidden_dim):
                        if c == 0:
                            d_low[v][j] += a[c] * d_out[j]
                        elif c == 1:
                            d_low[v][j] -= a[c] * d_out[j]
                            d_H_in[v][j] += a[c] * d_out[j]
                        else:
                            d_H_in[v][j] += a[c] * d_out[j]
                # Softmax backward into the mixing logits.
                dot = sum(d_alpha[c] * a[c] for c in range(3))
                d_logits = [a[c] * (d_alpha[c] - dot) for c in range(3)]
                for c in range(3):
                    if d_logits[c] == 0.0:
                        continue
                    for j in range(self.hidden_dim):
                        self.gM[s][c][j] += d_logits[c] * hv[j]
                        d_H_in[v][j] += d_logits[c] * self.M[s][c][j]
                    self.gb_m[s][c] += d_logits[c]
            # low = S H_in, and S is symmetric, so the branch
            # gradient propagates back with the same operator.
            d_from_low = _apply_S(weights, d_low, graph.n)
            for v in range(graph.n):
                for j in range(self.hidden_dim):
                    d_H_in[v][j] += d_from_low[v][j]
            d_H = d_H_in

        # Encoder backward.
        for v in range(graph.n):
            dh = d_H[v]
            if not any(dh):
                continue
            x = graph.features[v]
            for j in range(self.hidden_dim):
                d_pre = dh[j] * (1.0 if pre1[v][j] > 0.0 else 0.0)
                if d_pre == 0.0:
                    continue
                for k in range(self.in_dim):
                    self.gW1[j][k] += d_pre * x[k]
                self.gb1[j] += d_pre

        # SGD update.
        for j in range(self.hidden_dim):
            for k in range(self.in_dim):
                self.W1[j][k] -= self.lr * self.gW1[j][k]
            self.b1[j] -= self.lr * self.gb1[j]
            self.w_out[j] -= self.lr * self.gw_out[j]
        for s in range(self.steps):
            for c in range(3):
                for j in range(self.hidden_dim):
                    self.M[s][c][j] -= self.lr * self.gM[s][c][j]
                self.b_m[s][c] -= self.lr * self.gb_m[s][c]
        self.b_out -= self.lr * self.gb_out
        return loss

    # -- checkpointing ------------------------------------------------------

    def state_dict(self):
        return {
            "W1": copy.deepcopy(self.W1),
            "b1": copy.deepcopy(self.b1),
            "M": copy.deepcopy(self.M),
            "b_m": copy.deepcopy(self.b_m),
            "w_out": copy.deepcopy(self.w_out),
            "b_out": self.b_out,
        }

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.M = copy.deepcopy(state["M"])
        self.b_m = copy.deepcopy(state["b_m"])
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
