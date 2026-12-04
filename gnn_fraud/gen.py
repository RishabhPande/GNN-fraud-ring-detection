"""Generalized graph convolution (GENConv, from DeeperGCN,
Li et al., 2020), from scratch.

Every aggregator in this repo commits to one way of pooling a
neighborhood: mean (GraphSAGE, GCN), sum (GIN, GraphConv), or
max (the GraphSAGE pooling aggregator). GENConv's softmax
aggregation refuses to commit. Per node and per dimension it
takes a temperature-weighted average of the neighbor states::

    w_u = exp(beta * h_u) / sum_{w in N(v)} exp(beta * h_w)
    agg_v = sum_u w_u * h_u        (per dimension, elementwise)

with one learnable temperature ``beta`` per layer. The family
this spans is exact at its ends and in its middle:

* ``beta = 0``: every weight is equal, so ``agg`` is exactly
  the neighbor *mean*.
* ``beta -> +inf``: the weight concentrates on the largest
  neighbor state per dimension, so ``agg`` approaches the
  elementwise *max*.
* ``beta < 0``: the weight concentrates on the *smallest*
  neighbor state, an anti-max the optimizer is free to use.

That interpolation is the experiment this generator is built
for. On the dense ring, mean aggregation is the fragile one
(AUC 0.539-0.728 on seeds 8-9) and max-pool is perfect on every
seed, so a layer that can *learn* where on the mean-to-max axis
to sit, per layer, tests whether the max-pool result is about
the pooling aggregator's learned transform or about the max
itself. Here there is no per-neighbor transform before the
pool: the softmax reads the neighbor states directly.

Layer definition (this repo's version drops DeeperGCN's edge
features and message MLP, keeping the aggregation and the
separate self term)::

    out_v = relu(W_self @ h_v + W_agg @ agg_v + b)

Backprop is per-dimension decoupled, which is what makes the
softmax aggregation cheap to differentiate exactly: the weight
for dimension ``j`` depends only on the neighbors' ``j``-th
coordinates, so

    d agg_j / d h_u,j = w_u * (1 + beta * (h_u,j - agg_j))
    d agg_j / d beta  = sum_u w_u * h_u,j * (h_u,j - agg_j)

(the second line is the weighted variance of the neighbor
states in that dimension: beta only moves where neighbors
disagree). An isolated node has an empty neighborhood, so its
aggregation is exactly zero and no gradient flows through the
aggregation branch for it. All linear algebra is hand-rolled
lists-of-floats - no numpy, no torch.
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


def _softmax_weights_for(graph, H, beta: float, v: int):
    """Softmax-aggregation weights for node ``v``: a list over
    its sorted neighbors of per-dimension weight lists. The
    weights in each dimension sum to exactly 1 (up to float
    rounding) when the neighborhood is non-empty."""
    neigh = graph.neighbors(v)
    if not neigh:
        return neigh, []
    width = len(H[0])
    weights = [[0.0] * width for _ in neigh]
    for j in range(width):
        scores = [beta * H[u][j] for u in neigh]
        shift = max(scores)
        exps = [math.exp(s - shift) for s in scores]
        total = sum(exps)
        for i in range(len(neigh)):
            weights[i][j] = exps[i] / total
    return neigh, weights


def softmax_aggregation(graph, H, beta: float):
    """The GENConv aggregation itself: per node, per dimension,
    the ``beta``-softmax-weighted average of the neighbor
    states. ``beta = 0`` is exactly the neighbor mean; an
    isolated node's row is exactly zero."""
    if len(H) != graph.n:
        raise ValueError("H must have one row per node")
    if any(len(row) != len(H[0]) for row in H):
        raise ValueError("all hidden rows must share one width")
    out = []
    for v in range(graph.n):
        neigh, weights = _softmax_weights_for(graph, H, beta, v)
        width = len(H[0])
        agg = [0.0] * width
        for i, u in enumerate(neigh):
            hu = H[u]
            wu = weights[i]
            for j in range(width):
                agg[j] += wu[j] * hu[j]
        out.append(agg)
    return out


def softmax_weights(graph, H, beta: float, v: int):
    """Read one node's aggregation weights back: returns
    ``(neighbors, weights)`` where ``weights[i][j]`` is the
    weight neighbor ``i`` receives in dimension ``j``."""
    if len(H) != graph.n:
        raise ValueError("H must have one row per node")
    return _softmax_weights_for(graph, H, beta, v)


class GENLayer:
    """One GENConv layer: a separate self matrix and
    aggregation matrix over the softmax aggregation, plus ReLU.

    ``beta`` is a single learnable scalar for the layer,
    trained by gradient descent like every other parameter.
    """

    def __init__(self, in_dim: int, out_dim: int, beta: float = 1.0,
                 lr: float = 0.1, seed: int = 0):
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("layer dimensions must be positive")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.lr = lr
        self.beta = float(beta)
        self.W_self = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.W_agg = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.b = [0.0] * out_dim
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW_self = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.gW_agg = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.gb = [0.0] * self.out_dim
        self.gbeta = 0.0

    def forward(self, graph, H):
        """Returns (out, cache). ``out[v]`` is the ReLU output
        for every node; the cache carries everything the
        backward pass needs, including per-node weights."""
        n = graph.n
        agg_all = []
        weights_all = []
        neigh_all = []
        for v in range(n):
            neigh, weights = _softmax_weights_for(graph, H, self.beta, v)
            width = self.in_dim
            agg = [0.0] * width
            for i, u in enumerate(neigh):
                hu = H[u]
                wu = weights[i]
                for j in range(width):
                    agg[j] += wu[j] * hu[j]
            agg_all.append(agg)
            weights_all.append(weights)
            neigh_all.append(neigh)
        pre = []
        out = []
        for v in range(n):
            hv = H[v]
            av = agg_all[v]
            row_pre = []
            for r in range(self.out_dim):
                s = self.b[r]
                ws = self.W_self[r]
                wa = self.W_agg[r]
                for k in range(self.in_dim):
                    s += ws[k] * hv[k] + wa[k] * av[k]
                row_pre.append(s)
            pre.append(row_pre)
            out.append([p if p > 0.0 else 0.0 for p in row_pre])
        cache = {
            "H": H,
            "agg": agg_all,
            "weights": weights_all,
            "neigh": neigh_all,
            "pre": pre,
        }
        return out, cache

    def backward(self, graph, cache, d_out):
        """Accumulate parameter gradients and return the gradient
        with respect to the layer input ``H``."""
        H = cache["H"]
        agg_all = cache["agg"]
        weights_all = cache["weights"]
        neigh_all = cache["neigh"]
        pre = cache["pre"]
        n = graph.n
        d_H = [[0.0] * self.in_dim for _ in range(n)]
        for v in range(n):
            d_pre = [
                d_out[v][r] * (1.0 if pre[v][r] > 0.0 else 0.0)
                for r in range(self.out_dim)
            ]
            if not any(d_pre):
                continue
            hv = H[v]
            av = agg_all[v]
            d_agg = [0.0] * self.in_dim
            for r in range(self.out_dim):
                d = d_pre[r]
                if d == 0.0:
                    continue
                ws = self.W_self[r]
                wa = self.W_agg[r]
                for k in range(self.in_dim):
                    self.gW_self[r][k] += d * hv[k]
                    self.gW_agg[r][k] += d * av[k]
                    d_H[v][k] += d * ws[k]
                    d_agg[k] += d * wa[k]
                self.gb[r] += d
            neigh = neigh_all[v]
            if not neigh:
                continue
            weights = weights_all[v]
            for j in range(self.in_dim):
                g = d_agg[j]
                if g == 0.0:
                    continue
                agg_j = av[j]
                for i, u in enumerate(neigh):
                    w = weights[i][j]
                    diff = H[u][j] - agg_j
                    d_H[u][j] += g * w * (1.0 + self.beta * diff)
                    self.gbeta += g * w * H[u][j] * diff
        return d_H

    def step(self) -> None:
        for r in range(self.out_dim):
            for k in range(self.in_dim):
                self.W_self[r][k] -= self.lr * self.gW_self[r][k]
                self.W_agg[r][k] -= self.lr * self.gW_agg[r][k]
            self.b[r] -= self.lr * self.gb[r]
        self.beta -= self.lr * self.gbeta

    def state_dict(self):
        return {
            "W_self": copy.deepcopy(self.W_self),
            "W_agg": copy.deepcopy(self.W_agg),
            "b": copy.deepcopy(self.b),
            "beta": self.beta,
        }

    def load_state_dict(self, state) -> None:
        self.W_self = copy.deepcopy(state["W_self"])
        self.W_agg = copy.deepcopy(state["W_agg"])
        self.b = copy.deepcopy(state["b"])
        self.beta = float(state["beta"])
        self.zero_grad()


class GraphGEN:
    """Two GENConv layers and a linear sigmoid head.

    ``predict`` takes a graph and target node ids and returns
    ``{v: probability}``, matching the other models' interface,
    so the shared training/evaluation protocol applies unchanged.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        beta_init: float = 1.0,
        lr: float = 0.1,
        seed: int = 0,
    ):
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.layer1 = GENLayer(in_dim, hidden_dim, beta=beta_init,
                               lr=lr, seed=seed)
        self.layer2 = GENLayer(hidden_dim, hidden_dim, beta=beta_init,
                               lr=lr, seed=seed + 1)
        rng = random.Random(seed + 2)
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.layer1.zero_grad()
        self.layer2.zero_grad()
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    def betas(self) -> tuple[float, float]:
        """The two layers' learned temperatures, layer 1 first."""
        return (self.layer1.beta, self.layer2.beta)

    # -- forward ----------------------------------------------------------

    def forward(self, graph, targets: list[int]):
        """Forward pass over the whole graph. Returns (probs dict,
        cache) with probs only for the requested targets."""
        h1, cache1 = self.layer1.forward(graph, graph.features)
        h2, cache2 = self.layer2.forward(graph, h1)
        probs: dict[int, float] = {}
        for v in targets:
            logit = (sum(w * zj for w, zj in zip(self.w_out, h2[v]))
                     + self.b_out)
            probs[v] = _sigmoid(logit)
        cache = {
            "layer1": cache1,
            "layer2": cache2,
            "h2": h2,
            "targets": list(targets),
        }
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    # -- training step -----------------------------------------------------

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        """One SGD step on ``targets``. Returns mean weighted BCE
        loss. ``lr=0.0`` on the layers and head accumulates
        gradients without moving the weights, which the numeric
        gradient check relies on (the head's step is applied
        manually here, scaled by ``self.lr``)."""
        self.zero_grad()
        probs, cache = self.forward(graph, targets)
        h2 = cache["h2"]

        B = len(targets)
        wts = {v: (pos_weight if labels[v] == 1 else 1.0)
               for v in targets}
        loss = sum(wts[v] * _bce(probs[v], labels[v])
                   for v in targets) / B

        d_h2 = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            dl = wts[v] * (probs[v] - labels[v]) / B
            if dl == 0.0:
                continue
            for j in range(self.hidden_dim):
                d_h2[v][j] = dl * self.w_out[j]
                self.gw_out[j] += dl * h2[v][j]
            self.gb_out += dl

        d_h1 = self.layer2.backward(graph, cache["layer2"], d_h2)
        self.layer1.backward(graph, cache["layer1"], d_h1)

        self.layer1.step()
        self.layer2.step()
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
        self.zero_grad()
