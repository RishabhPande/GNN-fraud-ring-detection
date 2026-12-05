"""Elastic GNN propagation (Liu et al., 2021), from scratch,
in a simplified filter form.

Elastic GNNs replace the plain smoothing objective with an
elastic net: an L2 term that pulls a node's state toward its
neighbours, plus an L1 term on the *differences* between
connected nodes. The L2 term smooths. The L1 term is the
interesting half for fraud: L1 does not pay quadratically for
a large disagreement, so a node that genuinely differs from
its neighbourhood, a bridge account sitting between a ring
and the background, say, is allowed to keep differing instead
of being averaged away, while small disagreements, the noise
level, are still smoothed out.

The proximal step for an L1 penalty is soft-thresholding, so
one propagation step in this simplified form is::

    H^(0)_v = relu(W1 @ x_v + b1)              (MLP encoder)
    low      = S_hat H                         (L2 smoothing)
    high     = H - low                         (disagreement)
    shrunk   = soft_threshold(high, tau)       (L1 proximal)
    H'       = (1 - alpha) * (low + shrunk) + alpha * H^(0)
    logit    = w_out . H'_v + b_out            (after `steps`)

    S_hat = D_hat^{-1/2} (A + I) D_hat^{-1/2}

the self-looped symmetric normalization the GCN family uses,
so the operator is symmetric and its backward pass is itself.

Two extremes pin the design down. At ``tau = 0`` the shrink
is the identity, ``low + shrunk`` is exactly ``H``, and the
step is pure teleport, ``(1 - alpha) * H + alpha * H^(0)``:
no smoothing at all. As ``tau`` grows past every
disagreement, ``shrunk`` is zero everywhere and the step is
the plain low-pass propagation SGC uses, plus teleport. In
between, disagreements below ``tau`` are smoothed away and
disagreements above it survive, reduced by exactly ``tau``:
``low + shrunk = H - sign(high) * tau``. That split, noise
smoothed, structure preserved, is the whole mechanism, and
``preserved_disagreement(graph, v)`` reads back how much of
a node's disagreement the L1 term let through at each step.

The honest limitation: ``tau`` is a single global threshold
on the hidden scale, not learned per node or per dimension,
so if the encoder rescales its states the effective
threshold moves with it. The mechanism is still the right
unit for graphs where most edges agree and a few, the ones
that matter, do not.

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


def soft_threshold(x: float, tau: float) -> float:
    """The L1 proximal operator: shrink ``x`` toward zero by
    ``tau``, killing it entirely inside ``[-tau, tau]``."""
    if tau < 0:
        raise ValueError("tau must be non-negative")
    if x > tau:
        return x - tau
    if x < -tau:
        return x + tau
    return 0.0


def elastic_step(graph, H, H0, alpha: float = 0.1,
                 tau: float = 0.05, weights=None):
    """Apply one elastic propagation step to every node.
    Returns ``(H_new, lows, masks)`` where ``masks[v][j]`` is
    1.0 when dimension j of node v's disagreement survived
    the soft-threshold and 0.0 when it was smoothed away."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0, 1]")
    if tau < 0:
        raise ValueError("tau must be non-negative")
    if len(H) != graph.n or len(H0) != graph.n:
        raise ValueError("H and H0 must have one row per node")
    if any(len(row) != len(H0[0]) for row in H):
        raise ValueError("H and H0 must share a hidden width")
    if weights is None:
        weights = _norm_weights_self_loop(graph)
    lows = _apply_S(weights, H, graph.n)
    out = []
    masks = []
    for v in range(graph.n):
        row = []
        mask_row = []
        for j in range(len(H[v])):
            high = H[v][j] - lows[v][j]
            shrunk = soft_threshold(high, tau)
            mask_row.append(1.0 if abs(high) > tau else 0.0)
            row.append((1.0 - alpha) * (lows[v][j] + shrunk)
                       + alpha * H0[v][j])
        out.append(row)
        masks.append(mask_row)
    return out, lows, masks


class ElasticGNN:
    """Elastic GNN: an MLP encoder, ``steps`` elastic
    propagation steps (L2 smoothing plus L1 soft-thresholded
    disagreement, with teleport back to the encoded state),
    and a linear head. The propagation carries no parameters
    of its own: ``alpha`` and ``tau`` are hyperparameters, so
    only the encoder and the head train. ``predict`` matches
    the other models' interface, so the shared training
    protocol applies."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        steps: int = 2,
        lr: float = 0.5,
        seed: int = 0,
        alpha: float = 0.1,
        tau: float = 0.05,
    ):
        if steps <= 0:
            raise ValueError("steps must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must lie in [0, 1]")
        if tau < 0:
            raise ValueError("tau must be non-negative")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.steps = steps
        self.lr = lr
        self.alpha = alpha
        self.tau = tau
        self.W1 = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(hidden_dim)
        ]
        self.b1 = [0.0] * hidden_dim
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    # -- forward ----------------------------------------------------------

    def forward(self, graph, targets: list[int]):
        weights = _norm_weights_self_loop(graph)
        pre1 = []
        H0 = []
        for v in range(graph.n):
            x = graph.features[v]
            pre = [
                sum(w * xi for w, xi in zip(row, x)) + b
                for row, b in zip(self.W1, self.b1)
            ]
            pre1.append(pre)
            H0.append([p if p > 0.0 else 0.0 for p in pre])
        H = [list(row) for row in H0]
        step_cache = []
        for _ in range(self.steps):
            H_new, lows, masks = elastic_step(
                graph, H, H0, alpha=self.alpha, tau=self.tau,
                weights=weights)
            step_cache.append({"H_in": H, "lows": lows, "masks": masks})
            H = H_new
        probs: dict[int, float] = {}
        for v in targets:
            logit = (sum(w * zj for w, zj in zip(self.w_out, H[v]))
                     + self.b_out)
            probs[v] = _sigmoid(logit)
        cache = {
            "weights": weights,
            "pre1": pre1,
            "H0": H0,
            "steps": step_cache,
            "H_final": H,
            "targets": list(targets),
        }
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    def preserved_disagreement(self, graph, v: int):
        """Per step, the fraction of hidden dimensions where
        node ``v``'s disagreement with its smoothed state
        survived the soft-threshold. 0 means the step smoothed
        the node completely into its neighbourhood; 1 means
        every dimension's disagreement was large enough for
        the L1 term to preserve."""
        if not (0 <= v < graph.n):
            raise IndexError(f"node id out of range: {v}")
        _, cache = self.forward(graph, [v])
        out = []
        for step in cache["steps"]:
            mask = step["masks"][v]
            out.append(sum(mask) / len(mask))
        return out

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

        # The encoder state H0 is read by every step's teleport
        # term, so its gradient accumulates over steps as well
        # as through the step chain itself.
        d_H0 = [[0.0] * self.hidden_dim for _ in range(graph.n)]

        # Backward through the propagation steps, in reverse.
        # H' = (1-a) * (low + shrunk(high)) + a * H0 with
        # high = H - low and low = S H:
        #   d low = (1-a) * dH' * (1 - mask)
        #   d H (direct, via high) = (1-a) * dH' * mask
        #   d H0 += a * dH'
        # and S is symmetric, so d low propagates back with S.
        for s in reversed(range(self.steps)):
            step = cache["steps"][s]
            masks = step["masks"]
            d_combined = [[(1.0 - self.alpha) * d_H[v][j]
                           for j in range(self.hidden_dim)]
                          for v in range(graph.n)]
            for v in range(graph.n):
                for j in range(self.hidden_dim):
                    d_H0[v][j] += self.alpha * d_H[v][j]
            d_low = [[d_combined[v][j] * (1.0 - masks[v][j])
                      for j in range(self.hidden_dim)]
                     for v in range(graph.n)]
            d_from_low = _apply_S(weights, d_low, graph.n)
            d_H_in = [[0.0] * self.hidden_dim for _ in range(graph.n)]
            for v in range(graph.n):
                for j in range(self.hidden_dim):
                    d_H_in[v][j] = (d_combined[v][j] * masks[v][j]
                                    + d_from_low[v][j])
            d_H = d_H_in

        # H enters the chain as H0 itself, so the encoder's
        # gradient is the chain gradient plus the teleport one.
        for v in range(graph.n):
            for j in range(self.hidden_dim):
                d_H0[v][j] += d_H[v][j]

        # Encoder backward.
        for v in range(graph.n):
            dh = d_H0[v]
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
        self.b_out -= self.lr * self.gb_out
        return loss

    # -- checkpointing ------------------------------------------------------

    def state_dict(self):
        return {
            "W1": copy.deepcopy(self.W1),
            "b1": copy.deepcopy(self.b1),
            "w_out": copy.deepcopy(self.w_out),
            "b_out": self.b_out,
        }

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
