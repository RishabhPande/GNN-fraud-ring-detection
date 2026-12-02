"""Neural Graph Collaborative Filtering propagation (NGCF,
Wang et al., 2019), adapted from free embeddings to this repo's
feature encoder, from scratch.

Every other propagation layer in this repo treats a neighbour's
message as a function of the neighbour alone: ``W @ h_u``, however
it is weighted, gated, or normalised. NGCF is the one classic
design where the message also depends on the *pair*: alongside
the plain transformed neighbour it adds an interaction term, the
elementwise product of the target's and the neighbour's states
run through its own matrix::

    m_{v<-u} = c_{vu} (W1 @ h_u + W2 @ (h_v * h_u))
    pre_v    = sum_{u in N(v) + {v}} m_{v<-u} + b
    h'_v     = relu(pre_v)

    c_{vu} = 1 / sqrt((deg(v) + 1) (deg(u) + 1))

the self-looped symmetric normalisation the GCN family uses, so
an isolated node's only message is its self message. The product
term is the mechanism: a dimension contributes to the interaction
only where *both* endpoints are active in it, so the message a
ring member sends a fellow member differs from the one it sends
a background account even when their individual states look
alike - a pairwise signal the additive layers cannot express,
since for them the message is fixed before the target is known.

Two NGCF layers sit on the repo's usual MLP encoder (one linear
layer + ReLU into the hidden width, which the square interaction
matrices then preserve). Backprop runs through both terms: the
interaction's gradient reaches the neighbour scaled by the
target's state and the target scaled by the neighbour's state,
which is exactly the coupling that makes the layer more than a
sum of two additive layers. With ``W2 = 0`` the layer degrades
exactly to a GCN layer under the same normalisation (pinned in
the tests). All linear algebra is hand-rolled lists-of-floats -
no numpy, no torch.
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
    """Self-looped symmetric normalisation weights:
    ``c_{vu} = 1 / sqrt((deg(v) + 1) (deg(u) + 1))`` over
    ``N(v) + {v}``. Every node lists itself first, so an
    isolated node's propagated state is its self message only."""
    d = [graph.degree(v) + 1 for v in range(graph.n)]
    weights: list[list[tuple[int, float]]] = []
    for v in range(graph.n):
        row = [(v, 1.0 / d[v])]
        for u in sorted(set(graph.neighbors(v))):
            row.append((u, 1.0 / math.sqrt(d[v] * d[u])))
        weights.append(row)
    return weights


class NGCFLayer:
    """One NGCF propagation layer: square ``W1`` (additive term)
    and ``W2`` (interaction term), bias, ReLU output.

    ``forward(weights, H)`` takes the precomputed normalisation
    weights (see :func:`_norm_weights_self_loop`) and the input
    states, and returns ``(out, cache)``; ``backward(d_out,
    cache)`` accumulates parameter gradients and returns the
    gradient with respect to the input states.
    """

    def __init__(self, dim: int, rng: random.Random):
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        scale = math.sqrt(2.0 / (dim + dim))
        self.W1 = [
            [rng.uniform(-scale, scale) for _ in range(dim)]
            for _ in range(dim)
        ]
        self.W2 = [
            [rng.uniform(-scale, scale) for _ in range(dim)]
            for _ in range(dim)
        ]
        self.b = [0.0] * dim
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.dim for _ in range(self.dim)]
        self.gW2 = [[0.0] * self.dim for _ in range(self.dim)]
        self.gb = [0.0] * self.dim

    def forward(self, weights, H):
        n = len(H)
        dim = self.dim
        pre = []
        out = []
        for v in range(n):
            hv = H[v]
            acc = list(self.b)
            for u, c in weights[v]:
                hu = H[u]
                for j in range(dim):
                    w1 = self.W1[j]
                    w2 = self.W2[j]
                    s1 = 0.0
                    s2 = 0.0
                    for k in range(dim):
                        s1 += w1[k] * hu[k]
                        s2 += w2[k] * hv[k] * hu[k]
                    acc[j] += c * (s1 + s2)
            pre.append(acc)
            out.append([p if p > 0.0 else 0.0 for p in acc])
        cache = {"weights": weights, "H": H, "pre": pre}
        return out, cache

    def backward(self, d_out, cache):
        weights = cache["weights"]
        H = cache["H"]
        pre = cache["pre"]
        n = len(H)
        dim = self.dim
        dH = [[0.0] * dim for _ in range(n)]
        for v in range(n):
            d_pre = [
                d_out[v][j] * (1.0 if pre[v][j] > 0.0 else 0.0)
                for j in range(dim)
            ]
            if not any(d_pre):
                continue
            hv = H[v]
            # Transposed messages, shared by every neighbour term.
            t1 = [sum(self.W1[j][k] * d_pre[j] for j in range(dim))
                  for k in range(dim)]
            t2 = [sum(self.W2[j][k] * d_pre[j] for j in range(dim))
                  for k in range(dim)]
            for j in range(dim):
                self.gb[j] += d_pre[j]
            for u, c in weights[v]:
                hu = H[u]
                for j in range(dim):
                    dp = d_pre[j]
                    if dp == 0.0:
                        continue
                    gw1 = self.gW1[j]
                    gw2 = self.gW2[j]
                    for k in range(dim):
                        gw1[k] += c * dp * hu[k]
                        gw2[k] += c * dp * hv[k] * hu[k]
                du = dH[u]
                dv = dH[v]
                for k in range(dim):
                    du[k] += c * (t1[k] + t2[k] * hv[k])
                    dv[k] += c * t2[k] * hu[k]
        return dH

    def step(self, lr: float) -> None:
        for j in range(self.dim):
            for k in range(self.dim):
                self.W1[j][k] -= lr * self.gW1[j][k]
                self.W2[j][k] -= lr * self.gW2[j][k]
            self.b[j] -= lr * self.gb[j]

    def state_dict(self):
        return {
            "W1": copy.deepcopy(self.W1),
            "W2": copy.deepcopy(self.W2),
            "b": copy.deepcopy(self.b),
        }

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.W2 = copy.deepcopy(state["W2"])
        self.b = copy.deepcopy(state["b"])
        self.zero_grad()


class GraphNGCF:
    """NGCF: an MLP encoder (linear + ReLU) into the hidden
    width, two NGCF propagation layers at that width, and a
    linear head.

    ``predict`` takes a graph and target node ids and returns
    ``{v: probability}``, matching the other models' interface,
    so the shared training/evaluation protocol applies unchanged.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        lr: float = 0.5,
        seed: int = 0,
    ):
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.W_enc = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(hidden_dim)
        ]
        self.b_enc = [0.0] * hidden_dim
        self.layers = [NGCFLayer(hidden_dim, rng),
                       NGCFLayer(hidden_dim, rng)]
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW_enc = [[0.0] * self.in_dim
                       for _ in range(self.hidden_dim)]
        self.gb_enc = [0.0] * self.hidden_dim
        for layer in self.layers:
            layer.zero_grad()
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    # -- forward ----------------------------------------------------------

    def forward(self, graph, targets: list[int]):
        """Forward pass over the whole graph. Returns (probs dict,
        cache) with probs only for the requested targets."""
        weights = _norm_weights_self_loop(graph)
        pre_enc = []
        h = []
        for v in range(graph.n):
            x = graph.features[v]
            pre = [
                sum(w * xi for w, xi in zip(row, x)) + b
                for row, b in zip(self.W_enc, self.b_enc)
            ]
            pre_enc.append(pre)
            h.append([p if p > 0.0 else 0.0 for p in pre])
        layer_caches = []
        for layer in self.layers:
            h, cache = layer.forward(weights, h)
            layer_caches.append(cache)
        probs: dict[int, float] = {}
        for v in targets:
            logit = (sum(w * zj for w, zj in zip(self.w_out, h[v]))
                     + self.b_out)
            probs[v] = _sigmoid(logit)
        cache = {
            "weights": weights,
            "pre_enc": pre_enc,
            "layer_caches": layer_caches,
            "h_final": h,
            "targets": list(targets),
        }
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        """Inference - the propagation is deterministic, so this
        is exact."""
        probs, _ = self.forward(graph, targets)
        return probs

    # -- training step -----------------------------------------------------

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        """One SGD step on ``targets``. Returns mean weighted BCE
        loss. ``lr=0.0`` accumulates gradients without moving the
        weights, which the numeric gradient check relies on."""
        self.zero_grad()
        probs, cache = self.forward(graph, targets)
        pre_enc = cache["pre_enc"]
        layer_caches = cache["layer_caches"]
        h_final = cache["h_final"]

        B = len(targets)
        wts = {v: (pos_weight if labels[v] == 1 else 1.0)
               for v in targets}
        loss = sum(wts[v] * _bce(probs[v], labels[v])
                   for v in targets) / B

        d_h = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            dl = wts[v] * (probs[v] - labels[v]) / B
            if dl == 0.0:
                continue
            for j in range(self.hidden_dim):
                d_h[v][j] = dl * self.w_out[j]
                self.gw_out[j] += dl * h_final[v][j]
            self.gb_out += dl

        for layer, lcache in zip(reversed(self.layers),
                                 reversed(layer_caches)):
            d_h = layer.backward(d_h, lcache)

        for v in range(graph.n):
            dh = d_h[v]
            if not any(dh):
                continue
            x = graph.features[v]
            for j in range(self.hidden_dim):
                d_pre = dh[j] * (1.0 if pre_enc[v][j] > 0.0 else 0.0)
                if d_pre == 0.0:
                    continue
                for k in range(self.in_dim):
                    self.gW_enc[j][k] += d_pre * x[k]
                self.gb_enc[j] += d_pre

        # SGD update.
        for j in range(self.hidden_dim):
            for k in range(self.in_dim):
                self.W_enc[j][k] -= self.lr * self.gW_enc[j][k]
            self.b_enc[j] -= self.lr * self.gb_enc[j]
            self.w_out[j] -= self.lr * self.gw_out[j]
        for layer in self.layers:
            layer.step(self.lr)
        self.b_out -= self.lr * self.gb_out
        return loss

    # -- checkpointing ------------------------------------------------------

    def state_dict(self):
        return {
            "W_enc": copy.deepcopy(self.W_enc),
            "b_enc": copy.deepcopy(self.b_enc),
            "layers": [layer.state_dict() for layer in self.layers],
            "w_out": copy.deepcopy(self.w_out),
            "b_out": self.b_out,
        }

    def load_state_dict(self, state) -> None:
        self.W_enc = copy.deepcopy(state["W_enc"])
        self.b_enc = copy.deepcopy(state["b_enc"])
        for layer, lstate in zip(self.layers, state["layers"]):
            layer.load_state_dict(lstate)
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
