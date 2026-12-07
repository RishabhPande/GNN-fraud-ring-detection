"""Graph Autoencoder for link prediction (Kipf and Welling, 2016),
from scratch.

Every other model in this repo scores *accounts*. This one scores
*pairs*: given the wiring that has been observed, how likely is a
link that has not been seen yet? That is the hidden-link question
in a fraud investigation - two mule accounts that have not yet
transacted directly but sit in the same pocket are a link waiting
to happen, and a model that can rank unobserved pairs puts them
on the watch list before the money moves.

Architecture, exactly the paper's::

    H  = relu(S_hat X W1 + b1)          (GCN layer 1)
    Z  = S_hat H W2 + b2                (GCN layer 2, LINEAR)
    p(u, v) = sigmoid(z_u . z_v)        (inner-product decoder)

    S_hat = D_hat^{-1/2} (A + I) D_hat^{-1/2}

Two choices are the paper's and are load-bearing:

* **The second layer is linear.** The embeddings are the decoder's
  input, and a ReLU there would confine every embedding to the
  positive orthant, so every dot product would be non-negative and
  the decoder could never push a pair's score below sigmoid(0).
  The gradient check pins this: it runs the second layer with no
  activation mask.
* **The decoder has no parameters.** All the learning is in the
  encoder; a pair scores high exactly when the encoder places its
  endpoints in the same direction. That is also the honest limit:
  the score is symmetric, so this model cannot express directed
  or one-sided link propensity.

Training is on observed edges (label 1) against sampled non-edges
(label 0), with binary cross-entropy. The split helper
:func:`link_split` removes the validation edges from the graph
the encoder sees, so a held-out link is predicted from the
remaining wiring alone - scoring it on the full graph would leak
the answer through the edge itself.

All linear algebra is hand-rolled lists-of-floats - no numpy, no
torch.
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


def _norm_weights(graph) -> list[list[tuple[int, float]]]:
    """Self-looped symmetric normalization, as in
    :mod:`gnn_fraud.gcn`. Symmetric, so the backward pass reuses
    the same weights."""
    d_hat = [graph.degree(v) + 1 for v in range(graph.n)]
    weights: list[list[tuple[int, float]]] = []
    for v in range(graph.n):
        row = []
        for u in sorted(set(graph.neighbors(v)) | {v}):
            row.append((u, 1.0 / math.sqrt(d_hat[v] * d_hat[u])))
        weights.append(row)
    return weights


def _propagate(weights, H, n: int) -> list[list[float]]:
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


def link_score(z_u: list[float], z_v: list[float]) -> float:
    """The decoder: sigmoid of the embedding dot product."""
    if len(z_u) != len(z_v):
        raise ValueError("embedding widths must match")
    return _sigmoid(sum(a * b for a, b in zip(z_u, z_v)))


def positive_edges(graph) -> list[tuple[int, int]]:
    """Every undirected edge once, as (u, v) with u < v, sorted."""
    edges = []
    for u in range(graph.n):
        for v in graph.neighbors(u):
            if u < v:
                edges.append((u, v))
    return sorted(edges)


def sample_negative_edges(graph, count: int, seed: int = 0,
                          exclude: set | None = None) -> list[tuple[int, int]]:
    """``count`` non-edges (u, v), u < v, sampled deterministically.

    ``exclude`` names pairs that must not be sampled even though
    they are not edges of ``graph`` - the validation positives
    removed by :func:`link_split` are the case that matters:
    sampling one as a negative would train against a true link.
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    banned = set(exclude) if exclude else set()
    for u, v in positive_edges(graph):
        banned.add((u, v))
    rng = random.Random(seed)
    picked: list[tuple[int, int]] = []
    seen = set()
    attempts = 0
    max_attempts = max(1000, 50 * count)
    while len(picked) < count and attempts < max_attempts:
        attempts += 1
        u = rng.randrange(graph.n)
        v = rng.randrange(graph.n)
        if u == v:
            continue
        pair = (u, v) if u < v else (v, u)
        if pair in banned or pair in seen:
            continue
        seen.add(pair)
        picked.append(pair)
    if len(picked) < count:
        raise ValueError(
            f"only {len(picked)} non-edges available, asked for {count}")
    return picked


def link_split(graph, val_frac: float = 0.2, seed: int = 0):
    """Split edges into a training graph and held-out positives.

    Returns (train_graph, train_pos, val_pos). ``train_graph`` is
    a copy of ``graph`` (features and labels carried over) with
    the validation edges removed, so the encoder never sees the
    links it is asked to predict. Deterministic in ``seed``.
    """
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be in (0, 1)")
    from gnn_fraud.graph import Graph

    edges = positive_edges(graph)
    if len(edges) < 2:
        raise ValueError("need at least 2 edges to split")
    rng = random.Random(seed)
    shuffled = list(edges)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(edges) * val_frac))
    val_pos = sorted(shuffled[:n_val])
    train_pos = sorted(shuffled[n_val:])
    train_graph = Graph(graph.n, graph.feature_dim)
    for v in range(graph.n):
        train_graph.set_features(v, list(graph.features[v]))
        train_graph.set_label(v, graph.labels[v])
    val_set = set(val_pos)
    for u, v in edges:
        if (u, v) in val_set:
            continue
        t = None
        try:
            t = graph.edge_time(u, v)
        except IndexError:
            t = None
        train_graph.add_edge(u, v, time=t)
    return train_graph, train_pos, val_pos


class GraphAutoEncoder:
    """Two-layer GCN encoder with an inner-product decoder.

    ``embeddings(graph)`` returns the Z matrix (one row per node);
    ``predict_links(graph, pairs)`` returns a list of probabilities
    aligned with ``pairs``.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 16,
                 emb_dim: int = 16, lr: float = 0.5, seed: int = 0):
        if hidden_dim <= 0 or emb_dim <= 0:
            raise ValueError("hidden_dim and emb_dim must be positive")
        rng = random.Random(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.emb_dim = emb_dim
        self.lr = lr
        s1 = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.W1 = [[rng.uniform(-s1, s1) for _ in range(in_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim
        s2 = math.sqrt(2.0 / (hidden_dim + emb_dim))
        self.W2 = [[rng.uniform(-s2, s2) for _ in range(hidden_dim)]
                   for _ in range(emb_dim)]
        self.b2 = [0.0] * emb_dim
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.gW2 = [[0.0] * self.hidden_dim for _ in range(self.emb_dim)]
        self.gb2 = [0.0] * self.emb_dim

    # -- forward ----------------------------------------------------------

    def forward(self, graph):
        """Full-graph forward. Returns (Z, cache)."""
        weights = _norm_weights(graph)
        agg1 = _propagate(weights, graph.features, graph.n)
        pre1 = [[sum(w * a for w, a in zip(row, agg1[v])) + self.b1[j]
                 for j, row in enumerate(self.W1)]
                for v in range(graph.n)]
        h1 = [[p if p > 0.0 else 0.0 for p in row] for row in pre1]
        agg2 = _propagate(weights, h1, graph.n)
        z = [[sum(w * a for w, a in zip(row, agg2[v])) + self.b2[j]
              for j, row in enumerate(self.W2)]
             for v in range(graph.n)]
        cache = {"weights": weights, "agg1": agg1, "pre1": pre1,
                 "h1": h1, "agg2": agg2}
        return z, cache

    def embeddings(self, graph) -> list[list[float]]:
        z, _ = self.forward(graph)
        return z

    def predict_links(self, graph, pairs) -> list[float]:
        z = self.embeddings(graph)
        return [link_score(z[u], z[v]) for u, v in pairs]

    # -- training step ------------------------------------------------------

    def train_batch(self, graph, pairs, labels) -> float:
        """One SGD step on (pair, label) examples. Returns mean BCE.

        ``lr=0.0`` accumulates gradients without moving the weights,
        which the numeric gradient check relies on.
        """
        if len(pairs) != len(labels):
            raise ValueError("pairs and labels must have the same length")
        if not pairs:
            raise ValueError("pairs must be non-empty")
        self.zero_grad()
        z, cache = self.forward(graph)
        weights = cache["weights"]
        pre1, agg1, agg2 = cache["pre1"], cache["agg1"], cache["agg2"]
        n = graph.n
        B = len(pairs)

        probs = [link_score(z[u], z[v]) for u, v in pairs]
        loss = sum(_bce(p, y) for p, y in zip(probs, labels)) / B

        d_z = [[0.0] * self.emb_dim for _ in range(n)]
        for (u, v), p, y in zip(pairs, probs, labels):
            dl = (p - y) / B
            if dl == 0.0:
                continue
            for j in range(self.emb_dim):
                d_z[u][j] += dl * z[v][j]
                d_z[v][j] += dl * z[u][j]

        # Layer 2 (linear): d_pre2 = d_z, then W2/b2 grads over agg2,
        # and d_agg2 = W2^T d_pre2, spread back through S_hat.
        d_agg2 = [[0.0] * self.hidden_dim for _ in range(n)]
        for v in range(n):
            dv = d_z[v]
            if not any(dv):
                continue
            for i in range(self.emb_dim):
                di = dv[i]
                if di == 0.0:
                    continue
                for j in range(self.hidden_dim):
                    self.gW2[i][j] += di * agg2[v][j]
                self.gb2[i] += di
            for j in range(self.hidden_dim):
                d_agg2[v][j] = sum(self.W2[i][j] * dv[i]
                                   for i in range(self.emb_dim))
        d_h1 = _propagate(weights, d_agg2, n)

        # Layer 1 (ReLU): mask, W1/b1 grads over agg1, features are leaves.
        for v in range(n):
            dv = d_h1[v]
            if not any(dv):
                continue
            for i in range(self.hidden_dim):
                d_pre = dv[i] * (1.0 if pre1[v][i] > 0.0 else 0.0)
                if d_pre == 0.0:
                    continue
                for j in range(self.in_dim):
                    self.gW1[i][j] += d_pre * agg1[v][j]
                self.gb1[i] += d_pre

        for i in range(self.hidden_dim):
            for j in range(self.in_dim):
                self.W1[i][j] -= self.lr * self.gW1[i][j]
            self.b1[i] -= self.lr * self.gb1[i]
        for i in range(self.emb_dim):
            for j in range(self.hidden_dim):
                self.W2[i][j] -= self.lr * self.gW2[i][j]
            self.b2[i] -= self.lr * self.gb2[i]
        return loss

    # -- checkpointing ------------------------------------------------------

    def state_dict(self):
        return {"W1": copy.deepcopy(self.W1), "b1": copy.deepcopy(self.b1),
                "W2": copy.deepcopy(self.W2), "b2": copy.deepcopy(self.b2)}

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.W2 = copy.deepcopy(state["W2"])
        self.b2 = copy.deepcopy(state["b2"])
        self.zero_grad()
