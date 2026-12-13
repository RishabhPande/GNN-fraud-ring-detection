"""Graph Random Neural Network (GRAND, Feng et al., 2020),
from scratch.

Every propagation model in this repo trains on the graph as
given: the encoder reads each account's profile exactly as the
generator wrote it, every epoch, so nothing stops the encoder
from memorizing the profiles it has seen. GRAND's answer is an
augmentation on the *nodes*, not the edges (DropEdge drops
edges; this drops profiles): before each propagation, every
node's feature vector is independently zeroed with probability
``drop_rate`` and the survivors are scaled up by
``1 / (1 - drop_rate)`` to keep the expected input fixed - the
paper's DropNode. The dropped node's *state* is not lost: the
propagation refills it from its neighbours, so the model is
trained, over and over, to score accounts whose own profile is
missing and only the wiring speaks. That is a deployment
condition this repo has not trained for before - a freshly
opened account, or one whose profile fields failed to load,
attached to a ring by its transactions alone::

    X_tilde  = dropnode(X)          (training only, per batch)
    H^(0)_v  = relu(W1 @ x_tilde_v + b1)     (MLP encoder)
    Z_v      = (1 / (K + 1)) sum_k (S_hat^k H^(0))_v
    logit    = w_out . Z_v + b_out

with ``S_hat`` the self-looped symmetric normalization S2GC
propagates with (reused from :mod:`gnn_fraud.s2gc`), so at
inference, where nothing is dropped, the model is exactly an
S2GC-shaped averaged propagation - the augmentation is the
whole difference, which makes the comparison clean: same
filter, same head, one trained with profiles randomly deleted
and one not.

Two honest scopings. First, the paper averages several
DropNode samples per step and adds a consistency regularizer
pulling the samples' predictions together; this implementation
draws one sample per batch and omits the consistency term, so
what is tested here is DropNode plus averaged propagation, not
the full GRAND objective. Second, DropNode at rate 0 is exactly
the deterministic model, and the numeric gradient check runs in
that mode, since a sampled mask is not a differentiable input.

All linear algebra is hand-rolled lists of floats, no numpy,
no torch, like the rest of this repo.
"""

from __future__ import annotations

import copy
import math
import random

from gnn_fraud.s2gc import averaged_propagation, propagation_powers


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _bce(p: float, y: int) -> float:
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def sample_node_keep_mask(n: int, drop_rate: float,
                     rng: random.Random) -> list[bool]:
    """One DropNode keep mask: each of the ``n`` nodes is kept
    independently with probability ``1 - drop_rate``. Drawn from
    the caller's ``rng`` so a run's mask stream is reproducible
    from its seed and does not disturb any other stream."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must be in [0, 1)")
    return [rng.random() >= drop_rate for _ in range(n)]


def dropnode(features: list[list[float]], keep_mask: list[bool],
             drop_rate: float) -> list[list[float]]:
    """Apply a keep mask to feature rows: dropped rows become
    zeros, kept rows are scaled by ``1 / (1 - drop_rate)`` so
    the expected row equals the original (inverted dropout, on
    whole nodes instead of single coordinates). At
    ``drop_rate = 0`` every row must be kept and the output is
    an exact copy."""
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must be in [0, 1)")
    if len(features) != len(keep_mask):
        raise ValueError("keep_mask must have one entry per row")
    scale = 1.0 / (1.0 - drop_rate)
    out = []
    for row, keep in zip(features, keep_mask):
        if keep:
            out.append([scale * x for x in row])
        else:
            out.append([0.0] * len(row))
    return out


class GraphGRAND:
    """GRAND: an MLP encoder, DropNode feature augmentation
    during training, a parameter-free averaged propagation of
    order ``K`` over the hidden states, and a linear head.
    ``predict`` never drops, so scoring is deterministic and
    matches the other models' interface."""

    def __init__(self, in_dim: int, hidden_dim: int = 16, K: int = 5,
                 lr: float = 0.5, seed: int = 0,
                 drop_rate: float = 0.5):
        if K < 0:
            raise ValueError("K must be non-negative")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 <= drop_rate < 1.0:
            raise ValueError("drop_rate must be in [0, 1)")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.K = K
        self.lr = lr
        self.drop_rate = drop_rate
        self.W1 = [[rng.uniform(-scale, scale) for _ in range(in_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        # A dedicated stream for the DropNode masks, so mask
        # draws never shift the init or shuffling streams.
        self._drop_rng = random.Random(seed + 1000003)
        self.last_keep_mask_: list[bool] | None = None
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    def forward(self, graph, targets: list[int], features=None):
        if features is None:
            features = graph.features
        pre1, h0 = [], []
        for v in range(graph.n):
            x = features[v]
            pre = [sum(w * xi for w, xi in zip(row, x)) + b
                   for row, b in zip(self.W1, self.b1)]
            pre1.append(pre)
            h0.append([p if p > 0.0 else 0.0 for p in pre])
        z = averaged_propagation(graph, h0, self.K)
        probs: dict[int, float] = {}
        for v in targets:
            logit = sum(w * zj for w, zj in zip(self.w_out, z[v])) + self.b_out
            probs[v] = _sigmoid(logit)
        cache = {"pre1": pre1, "h0": h0, "z": z,
                 "features": features, "targets": list(targets)}
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        """One SGD step on one fresh DropNode sample. Returns
        mean weighted BCE. With ``drop_rate = 0`` (or ``lr =
        0.0`` gradient accumulation in that mode) the step is
        deterministic, which the numeric gradient check relies
        on: it runs at ``drop_rate = 0``."""
        self.zero_grad()
        if self.drop_rate > 0.0:
            mask = sample_node_keep_mask(graph.n, self.drop_rate,
                                    self._drop_rng)
            features = dropnode(graph.features, mask, self.drop_rate)
        else:
            mask = [True] * graph.n
            features = graph.features
        self.last_keep_mask_ = mask
        probs, cache = self.forward(graph, targets, features=features)
        pre1, z = cache["pre1"], cache["z"]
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
        # The averaged propagation is symmetric, so its backward
        # is the same average applied to the output gradient.
        powers_d = propagation_powers(graph, d_z, self.K)
        scale = 1.0 / (self.K + 1)
        for v in range(graph.n):
            dh = [0.0] * self.hidden_dim
            for k in range(self.K + 1):
                pk = powers_d[k][v]
                for j in range(self.hidden_dim):
                    dh[j] += scale * pk[j]
            x = features[v]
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
        self.b_out -= self.lr * self.gb_out
        return loss

    def state_dict(self):
        return {"W1": copy.deepcopy(self.W1), "b1": copy.deepcopy(self.b1),
                "w_out": copy.deepcopy(self.w_out), "b_out": self.b_out}

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
