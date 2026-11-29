"""DropEdge GCN (Rong et al., 2020), from scratch.

DropEdge is a training-time augmentation for the repo's plain GCN
(:mod:`gnn_fraud.gcn`), not a new layer. Every epoch, each edge of
the graph is independently dropped with probability
``1 - keep_prob``; the two GCN layers then run on the *dropped*
graph, with the symmetric normalization recomputed on the kept
edges (degrees are the kept degrees plus the self-loop, exactly
the paper's renormalization). At inference the full graph is used,
deterministically::

    train:  H' = relu(S_hat(E_t) H W),   E_t ~ Bernoulli(keep_prob)
    score:  H' = relu(S_hat(E)   H W),   E = every edge

Why this matters on a fraud graph: a deployed detector never sees
the complete transaction graph - records arrive late, feeds drop
links, counterparties sit at other institutions. A model trained
on one fixed wiring can lean on a handful of specific edges; a
model trained on a fresh random subgraph every epoch has to spread
its evidence across the whole pocket, which is also the standard
DropEdge argument against overfitting and oversmoothing (each
epoch's propagation is a different random walk).

Two limiting cases pin the implementation:

* ``keep_prob = 1`` (or an all-keep mask) is *exactly* the plain
  GCN - same weights, bit-for-bit predictions - because the masked
  normalization is the GCN normalization.
* An empty mask leaves only the self-loops: every node aggregates
  exactly itself at weight 1, so the stack degrades to an MLP over
  each node's own features through the same matrices.

Masks are symmetric by construction: an edge is a single
``(min, max)`` key, kept or dropped for both directions at once,
so the masked adjacency stays symmetric and the backward pass
reuses the same weights, like the GCN's. A mask can be passed
explicitly to ``forward`` / ``train_batch`` (the numeric gradient
check and the hand-computed tests rely on that); training samples
a fresh one per epoch inside :func:`gnn_fraud.train.train_dropedge`.
All linear algebra is hand-rolled lists-of-floats - no numpy,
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


def all_edges(graph) -> list[tuple[int, int]]:
    """Every undirected edge once, as ``(min, max)`` keys, sorted."""
    edges = set()
    for v in range(graph.n):
        for u in graph.neighbors(v):
            edges.add((v, u) if v < u else (u, v))
    return sorted(edges)


def sample_keep_mask(graph, keep_prob: float,
                     rng: random.Random) -> frozenset:
    """Sample the kept-edge set for one epoch: each edge kept
    independently with probability ``keep_prob``. Deterministic
    for a given ``rng`` state. ``keep_prob = 1`` keeps everything,
    ``keep_prob = 0`` keeps nothing."""
    if not 0.0 <= keep_prob <= 1.0:
        raise ValueError("keep_prob must lie in [0, 1]")
    return frozenset(
        e for e in all_edges(graph) if rng.random() < keep_prob
    )


def masked_norm_weights(graph, keep=None) -> list[list[tuple[int, float]]]:
    """Symmetric normalization weights on the kept graph:
    ``c_vu = 1 / sqrt(d_v * d_u)`` over ``u in kept N(v) u {v}``,
    with ``d`` the kept degree plus the self-loop. ``keep=None``
    means every edge, which reproduces the plain GCN's weights
    exactly. Kept keys naming non-edges are rejected."""
    if keep is None:
        kept = [set(graph.neighbors(v)) for v in range(graph.n)]
    else:
        edge_set = set(all_edges(graph))
        for e in keep:
            if e not in edge_set:
                raise ValueError(f"keep mask names a non-edge: {e}")
        kept = [set() for _ in range(graph.n)]
        for u, v in keep:
            kept[u].add(v)
            kept[v].add(u)
    d_hat = [len(kept[v]) + 1 for v in range(graph.n)]
    weights: list[list[tuple[int, float]]] = []
    for v in range(graph.n):
        row = [(v, 1.0 / d_hat[v])]
        for u in sorted(kept[v]):
            row.append((u, 1.0 / math.sqrt(d_hat[v] * d_hat[u])))
        weights.append(row)
    return weights


class DropEdgeLayer:
    """One GCN layer over a masked graph:
    ``H' = relu(S_hat(keep) H W + b)``. Same parameters and init
    as :class:`gnn_fraud.gcn.GCNLayer`; the mask only changes the
    normalization weights the forward pass builds."""

    def __init__(self, in_dim: int, out_dim: int, rng: random.Random):
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.W = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.b = [0.0] * out_dim
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.gb = [0.0] * self.out_dim

    def forward(self, graph, H, keep=None):
        weights = masked_norm_weights(graph, keep)
        agg = []
        for v in range(graph.n):
            acc = [0.0] * self.in_dim
            for u, c in weights[v]:
                hu = H[u]
                for j in range(self.in_dim):
                    acc[j] += c * hu[j]
            agg.append(acc)
        pre = []
        out = []
        for a in agg:
            p = [sum(w * ai for w, ai in zip(row, a)) + b
                 for row, b in zip(self.W, self.b)]
            pre.append(p)
            out.append([x if x > 0.0 else 0.0 for x in p])
        return out, (weights, H, pre, agg)

    def backward(self, d_out, cache):
        """Backprop one masked layer. The masked adjacency is
        symmetric, so the reverse pass reuses the same weights."""
        weights, H, pre, agg = cache
        n = len(weights)
        d_pre = [
            [d * (1.0 if p > 0.0 else 0.0) for d, p in zip(d_out[v], pre[v])]
            for v in range(n)
        ]
        for v in range(n):
            dv = d_pre[v]
            if not any(dv):
                continue
            for i in range(self.out_dim):
                di = dv[i]
                if di == 0.0:
                    continue
                for j in range(self.in_dim):
                    self.gW[i][j] += di * agg[v][j]
                self.gb[i] += di
        d_agg = [
            [sum(self.W[i][j] * d_pre[v][i] for i in range(self.out_dim))
             for j in range(self.in_dim)]
            for v in range(n)
        ]
        d_H = [[0.0] * self.in_dim for _ in range(n)]
        for v in range(n):
            for u, c in weights[v]:
                du = d_agg[v]
                row = d_H[u]
                for j in range(self.in_dim):
                    row[j] += c * du[j]
        return d_H

    def step(self, lr: float) -> None:
        for i in range(self.out_dim):
            for j in range(self.in_dim):
                self.W[i][j] -= lr * self.gW[i][j]
            self.b[i] -= lr * self.gb[i]

    def state_dict(self):
        return {"W": copy.deepcopy(self.W), "b": copy.deepcopy(self.b)}

    def load_state_dict(self, state) -> None:
        self.W = copy.deepcopy(state["W"])
        self.b = copy.deepcopy(state["b"])
        self.zero_grad()


class DropEdgeGCN:
    """Two-layer GCN trained with DropEdge.

    ``predict`` always uses the full graph (no mask), matching the
    paper and the repo's deterministic-inference convention.
    ``train_batch`` takes an explicit ``keep`` mask so a training
    step is reproducible; :func:`gnn_fraud.train.train_dropedge`
    samples a fresh mask per epoch.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        keep_prob: float = 0.8,
        lr: float = 0.5,
        seed: int = 0,
    ):
        if not 0.0 <= keep_prob <= 1.0:
            raise ValueError("keep_prob must lie in [0, 1]")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.rng = random.Random(seed)
        self.hidden_dim = hidden_dim
        self.keep_prob = keep_prob
        self.lr = lr
        self.layer1 = DropEdgeLayer(in_dim, hidden_dim, self.rng)
        self.layer2 = DropEdgeLayer(hidden_dim, hidden_dim, self.rng)
        scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [self.rng.uniform(-scale, scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.gw_out = [0.0] * hidden_dim
        self.gb_out = 0.0

    # -- forward ----------------------------------------------------------

    def forward(self, graph, targets: list[int], keep=None):
        """Forward pass over the whole graph under mask ``keep``
        (``None`` = every edge). Returns (probs dict, cache)."""
        h1, cache1 = self.layer1.forward(graph, graph.features, keep)
        h2, cache2 = self.layer2.forward(graph, h1, keep)
        probs: dict[int, float] = {}
        for v in targets:
            z = sum(w * h for w, h in zip(self.w_out, h2[v])) + self.b_out
            probs[v] = _sigmoid(z)
        cache = {"h1": h1, "cache1": cache1, "h2": h2,
                 "cache2": cache2, "targets": list(targets)}
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        """Inference on the full graph - deterministic, no mask."""
        probs, _ = self.forward(graph, targets)
        return probs

    # -- training step -----------------------------------------------------

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0, keep=None) -> float:
        """One SGD step under mask ``keep``. Returns mean weighted
        BCE loss. ``lr=0.0`` accumulates gradients without moving
        the weights, which the numeric gradient check relies on."""
        self.layer1.zero_grad()
        self.layer2.zero_grad()
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

        probs, cache = self.forward(graph, targets, keep)
        h2, cache2 = cache["h2"], cache["cache2"]

        B = len(targets)
        wts = {v: (pos_weight if labels[v] == 1 else 1.0)
               for v in targets}
        loss = sum(wts[v] * _bce(probs[v], labels[v])
                   for v in targets) / B

        dh2 = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            dl = wts[v] * (probs[v] - labels[v]) / B
            for j in range(self.hidden_dim):
                self.gw_out[j] += dl * h2[v][j]
                dh2[v][j] = dl * self.w_out[j]
            self.gb_out += dl

        dh1 = self.layer2.backward(dh2, cache2)
        self.layer1.backward(dh1, cache["cache1"])

        self.layer1.step(self.lr)
        self.layer2.step(self.lr)
        for j in range(self.hidden_dim):
            self.w_out[j] -= self.lr * self.gw_out[j]
        self.b_out -= self.lr * self.gb_out
        return loss

    # -- checkpointing ------------------------------------------------------

    def state_dict(self):
        return {
            "layer1": self.layer1.state_dict(),
            "layer2": self.layer2.state_dict(),
            "w_out": copy.deepcopy(self.w_out),
            "b_out": self.b_out,
        }

    def load_state_dict(self, state) -> None:
        self.layer1.load_state_dict(state["layer1"])
        self.layer2.load_state_dict(state["layer2"])
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
