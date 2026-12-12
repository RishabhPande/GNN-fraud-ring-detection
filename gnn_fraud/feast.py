"""Feature-steered convolution (FeaStNet, Verma et al., 2017),
from scratch.

Every weighting mechanism in this repo so far assigns each
neighbour either one scalar (GAT, AGNN, the GENConv softmax) or
a fixed structural weight (the normalized adjacencies). FeaSt
assigns each *pair* a whole vector: for target ``v`` and
neighbour ``u`` (the node itself included), a learned linear map
on the concatenated endpoint states produces one logit per
kernel, softmaxed over kernels::

    s_m(v, u) = a_m . [h_v || h_u] + c_m
    q_m(v, u) = softmax_m(s(v, u))
    out_v     = relu(b + sum_u sum_m q_m(v, u) * (W_m @ h_u))

Each kernel ``m`` owns a full message matrix ``W_m``, so the
assignment does not just turn a neighbour up or down, it routes
the neighbour's state through a different linear map depending
on how the two endpoints' features correspond. That is the
mechanism this generator is built to stress: the ring's profiles
are camouflaged to look like background profiles, so a routing
rule that reads pairs of profiles starts, in principle, with
nothing to read - the same condition that left GAT's attention
diffuse and FiLM's modulation unspecialized. Whether the
*correspondence* can be learned anyway, because the encoder
states feeding layer 2 are trained with the routing in the loop
(the AGNN escape hatch), is the experiment.

Two exact limits pin the parameterization:

* ``M = 1``: the softmax over one kernel is exactly 1, so the
  layer is exactly a sum aggregation with the single kernel's
  matrix - the count-preserving GIN/GraphConv form.
* All assignment vectors zero (``a_m = 0``, ``c_m = 0``): every
  pair gets the uniform assignment ``1 / M``, so the layer is a
  sum aggregation through the average kernel matrix.

The aggregation is an unnormalized sum over neighbours (self
included), like the paper: neighbourhood count survives, which
the seed sweep says this generator rewards. Backprop runs
through the softmax Jacobian into both endpoints (the target
through the first half of ``a_m``, the neighbour through the
second half and through every kernel matrix). All linear
algebra is hand-rolled lists of floats, no numpy, no torch.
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


def softmax_assignments(logits: list[float]) -> list[float]:
    """Softmax over kernel logits for one pair. An empty list
    is rejected; a single logit gives exactly ``[1.0]``."""
    if not logits:
        raise ValueError("logits must be non-empty")
    shift = max(logits)
    exps = [math.exp(s - shift) for s in logits]
    total = sum(exps)
    return [e / total for e in exps]


class FeaStLayer:
    """One FeaSt layer: ``M`` kernel matrices, one assignment
    vector per kernel over the concatenated endpoint states,
    an unnormalized sum over neighbours plus self, and a ReLU.
    """

    def __init__(self, in_dim: int, out_dim: int, num_kernels: int = 3,
                 lr: float = 0.1, seed: int = 0):
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("layer dimensions must be positive")
        if num_kernels <= 0:
            raise ValueError("num_kernels must be positive")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_kernels = num_kernels
        self.lr = lr
        self.W = [
            [[rng.uniform(-scale, scale) for _ in range(in_dim)]
             for _ in range(out_dim)]
            for _ in range(num_kernels)
        ]
        a_scale = math.sqrt(1.0 / (2 * in_dim))
        self.A = [
            [rng.uniform(-a_scale, a_scale) for _ in range(2 * in_dim)]
            for _ in range(num_kernels)
        ]
        self.c = [0.0] * num_kernels
        self.b = [0.0] * out_dim
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW = [
            [[0.0] * self.in_dim for _ in range(self.out_dim)]
            for _ in range(self.num_kernels)
        ]
        self.gA = [
            [0.0] * (2 * self.in_dim) for _ in range(self.num_kernels)
        ]
        self.gc = [0.0] * self.num_kernels
        self.gb = [0.0] * self.out_dim

    def assignments(self, H, v: int, u: int) -> list[float]:
        """The kernel assignment ``q(v, u)`` for one ordered
        pair: a probability vector over the layer's kernels."""
        pair = list(H[v]) + list(H[u])
        logits = [
            sum(a * x for a, x in zip(self.A[m], pair)) + self.c[m]
            for m in range(self.num_kernels)
        ]
        return softmax_assignments(logits)

    def forward(self, graph, H):
        """Returns (out, cache) with the ReLU output for every
        node; the cache carries the per-pair assignments and the
        per-kernel messages the backward pass needs."""
        n = graph.n
        pre = [[0.0] * self.out_dim for _ in range(n)]
        pair_cache = []
        for v in range(n):
            neigh = [v] + graph.neighbors(v)
            entries = []
            acc = list(self.b)
            for u in neigh:
                q = self.assignments(H, v, u)
                msgs = []
                for m in range(self.num_kernels):
                    Wm = self.W[m]
                    msg = [
                        sum(Wm[r][k] * H[u][k] for k in range(self.in_dim))
                        for r in range(self.out_dim)
                    ]
                    msgs.append(msg)
                    if q[m] != 0.0:
                        for r in range(self.out_dim):
                            acc[r] += q[m] * msg[r]
                entries.append((u, q, msgs))
            pre[v] = acc
            pair_cache.append(entries)
        out = [[p if p > 0.0 else 0.0 for p in row] for row in pre]
        cache = {"H": H, "pairs": pair_cache, "pre": pre}
        return out, cache

    def backward(self, graph, cache, d_out):
        """Accumulate parameter gradients and return the gradient
        with respect to the layer input ``H``."""
        H = cache["H"]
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
            for r in range(self.out_dim):
                self.gb[r] += d_pre[r]
            for (u, q, msgs) in cache["pairs"][v]:
                dq = [0.0] * self.num_kernels
                for m in range(self.num_kernels):
                    if q[m] == 0.0:
                        continue
                    Wm = self.W[m]
                    msg = msgs[m]
                    for r in range(self.out_dim):
                        d = d_pre[r]
                        if d == 0.0:
                            continue
                        dq[m] += d * msg[r]
                        grow = self.gW[m][r]
                        hu = H[u]
                        for k in range(self.in_dim):
                            grow[k] += d * q[m] * hu[k]
                            d_H[u][k] += d * q[m] * Wm[r][k]
                dot = sum(q[m] * dq[m] for m in range(self.num_kernels))
                pair = list(H[v]) + list(H[u])
                for m in range(self.num_kernels):
                    ds = q[m] * (dq[m] - dot)
                    if ds == 0.0:
                        continue
                    grow = self.gA[m]
                    am = self.A[m]
                    for k in range(2 * self.in_dim):
                        grow[k] += ds * pair[k]
                    self.gc[m] += ds
                    for k in range(self.in_dim):
                        d_H[v][k] += ds * am[k]
                        d_H[u][k] += ds * am[self.in_dim + k]
        return d_H

    def step(self) -> None:
        for m in range(self.num_kernels):
            for r in range(self.out_dim):
                for k in range(self.in_dim):
                    self.W[m][r][k] -= self.lr * self.gW[m][r][k]
            for k in range(2 * self.in_dim):
                self.A[m][k] -= self.lr * self.gA[m][k]
            self.c[m] -= self.lr * self.gc[m]
        for r in range(self.out_dim):
            self.b[r] -= self.lr * self.gb[r]

    def state_dict(self):
        return {
            "W": copy.deepcopy(self.W),
            "A": copy.deepcopy(self.A),
            "c": copy.deepcopy(self.c),
            "b": copy.deepcopy(self.b),
        }

    def load_state_dict(self, state) -> None:
        self.W = copy.deepcopy(state["W"])
        self.A = copy.deepcopy(state["A"])
        self.c = copy.deepcopy(state["c"])
        self.b = copy.deepcopy(state["b"])
        self.zero_grad()


class GraphFeaSt:
    """Two FeaSt layers and a linear sigmoid head.

    ``predict`` takes a graph and target node ids and returns
    ``{v: probability}``, matching the other models' interface,
    so the shared training/evaluation protocol applies unchanged.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        num_kernels: int = 3,
        lr: float = 0.1,
        seed: int = 0,
    ):
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if num_kernels <= 0:
            raise ValueError("num_kernels must be positive")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_kernels = num_kernels
        self.lr = lr
        self.layer1 = FeaStLayer(in_dim, hidden_dim,
                                 num_kernels=num_kernels, lr=lr, seed=seed)
        self.layer2 = FeaStLayer(hidden_dim, hidden_dim,
                                 num_kernels=num_kernels, lr=lr,
                                 seed=seed + 1)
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

    def mean_assignment(self, graph, H, layer: int = 1):
        """Mean kernel assignment over all ordered pairs (self
        included) at one layer, read off the given states: a
        compact readout of how far the routing sits from the
        uniform ``1 / M`` start in aggregate."""
        lyr = self.layer1 if layer == 1 else self.layer2
        totals = [0.0] * self.num_kernels
        count = 0
        for v in range(graph.n):
            for u in [v] + graph.neighbors(v):
                q = lyr.assignments(H, v, u)
                for m in range(self.num_kernels):
                    totals[m] += q[m]
                count += 1
        return [t / count for t in totals]

    def forward(self, graph, targets: list[int]):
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
            "h1": h1,
            "h2": h2,
            "targets": list(targets),
        }
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        """One SGD step on ``targets``. Returns mean weighted BCE
        loss. ``lr=0.0`` accumulates gradients without moving the
        weights, which the numeric gradient check relies on."""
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
