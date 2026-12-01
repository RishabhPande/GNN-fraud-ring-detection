"""MoNet / GMMConv (Monti et al., 2017), from scratch.

Every other convolution in this repo weights a neighbour by a
number the *graph structure* fixes (a mean, a normalized sum) or
by a score computed from the *features* (attention). MoNet
weights a neighbour by where the edge sits in a continuous
pseudo-coordinate space, through a mixture of learnable Gaussian
kernels::

    p(v, u)   = [1 / sqrt(deg(v) + 1), 1 / sqrt(deg(u) + 1)]
    w_k(v, u) = exp(-0.5 * sum_d ((p_d - mu_kd) / sigma_kd)^2)
    agg_k(v)  = mean_{u in N(v) + {v}} w_k(v, u) * h_u
    h'_v      = relu(W_self @ h_v + sum_k W_k @ agg_k(v) + b)

The pseudo-coordinates here are degree based, the choice the
MoNet paper itself uses for graphs without geometric
coordinates: the first coordinate says how hub-like the target
is, the second how hub-like the source is. Each Gaussian kernel
``k`` has a learnable centre ``mu_k`` and a learnable width
``sigma_k`` (trained in log space, so the width stays
positive), and its own weight matrix ``W_k``, so a kernel is a
soft region of degree space with its own message transform: one
kernel can specialise in messages from low-degree background
accounts, another in messages between two hubs, which is
exactly the ring-versus-background distinction on this
generator, stated in coordinates instead of counts.

Two properties follow directly and the tests pin both:

* a kernel centred far from every pseudo-coordinate in the
  graph contributes an (almost) zero aggregation, so the
  mixture can switch regions off, and
* with a single kernel whose width grows without bound every
  weight tends to 1 and the layer tends to a mean aggregator
  with ``W_self`` and ``W_0`` as its two matrices.

Backprop runs through the kernels as well as the matrices:
the gradient w.r.t. a weight ``w_k(v, u)`` flows from the
aggregation, and from there
``dw / d mu_d = w * (p_d - mu_d) / sigma_d^2`` and
``dw / d log sigma_d = w * (p_d - mu_d)^2 / sigma_d^2``
(numeric-gradient-checked end to end, including ``mu`` and
``log_sigma`` set off their inits). Full-graph forward, like
the GCN family, since the degrees need the whole graph. All
linear algebra is hand-rolled lists-of-floats - no numpy,
no torch.
"""

from __future__ import annotations

import copy
import math
import random


def _matvec(W, x):
    return [sum(w * xi for w, xi in zip(row, x)) for row in W]


def _mat_t_vec(W, v):
    n_cols = len(W[0])
    return [sum(W[r][c] * v[r] for r in range(len(W))) for c in range(n_cols)]


def _relu(v):
    return [x if x > 0.0 else 0.0 for x in v]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _bce(p, y):
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def pseudo_coordinate(graph, v, u):
    """Degree pseudo-coordinate of the directed pair ``u -> v``:
    ``[1 / sqrt(deg(v) + 1), 1 / sqrt(deg(u) + 1)]``. An isolated
    node's self-pair is exactly ``[1.0, 1.0]``."""
    return [1.0 / math.sqrt(graph.degree(v) + 1.0),
            1.0 / math.sqrt(graph.degree(u) + 1.0)]


def gaussian_kernel_weights(p, mu, log_sigma):
    """Weight of one pseudo-coordinate ``p`` under every kernel:
    ``exp(-0.5 * sum_d ((p_d - mu_kd) / sigma_kd)^2)`` with
    ``sigma = exp(log_sigma)``. Returns one weight per kernel."""
    weights = []
    for k in range(len(mu)):
        total = 0.0
        for d in range(len(p)):
            sigma = math.exp(log_sigma[k][d])
            z = (p[d] - mu[k][d]) / sigma
            total += z * z
        weights.append(math.exp(-0.5 * total))
    return weights


def _kernel_centres(n_kernels):
    grid = [0.25, 0.55, 0.85]
    centres = []
    for k in range(n_kernels):
        centres.append([grid[(k // 3) % 3], grid[k % 3]])
    return centres


class GMMConvLayer:
    """Single MoNet layer: ``relu(W_self @ h_v + sum_k W_k @
    agg_k(v) + b)`` with ``agg_k`` the Gaussian-weighted mean
    over the node and its neighbours. Operates on the whole
    graph at once, so ``forward`` takes the full embedding
    list indexed by node id."""

    def __init__(self, in_dim, out_dim, rng, n_kernels=4):
        if in_dim <= 0 or out_dim <= 0:
            raise ValueError("in_dim and out_dim must be positive")
        if n_kernels <= 0:
            raise ValueError("n_kernels must be positive")
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.n_kernels = n_kernels
        self.pseudo_dim = 2
        self.W_self = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.W_kernels = [
            [[rng.uniform(-scale, scale) for _ in range(in_dim)]
             for _ in range(out_dim)]
            for _ in range(n_kernels)
        ]
        self.b = [0.0] * out_dim
        self.mu = _kernel_centres(n_kernels)
        self.log_sigma = [[math.log(0.3)] * self.pseudo_dim
                          for _ in range(n_kernels)]
        self.zero_grad()

    def zero_grad(self):
        self.gW_self = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.gW_kernels = [
            [[0.0] * self.in_dim for _ in range(self.out_dim)]
            for _ in range(self.n_kernels)
        ]
        self.gb = [0.0] * self.out_dim
        self.gmu = [[0.0] * self.pseudo_dim for _ in range(self.n_kernels)]
        self.glog_sigma = [[0.0] * self.pseudo_dim
                           for _ in range(self.n_kernels)]

    def sources(self, graph, v):
        """The aggregation set of ``v``: itself first, then its
        sorted neighbours."""
        return [v] + graph.neighbors(v)

    def forward(self, graph, H):
        """Returns (H_out, cache). The cache holds, per node, its
        source list, pseudo-coordinates, kernel weights and
        per-kernel aggregations, plus the pre-activations."""
        all_aggs, all_sources, all_p, all_w, pre = [], [], [], [], []
        for v in range(graph.n):
            src = self.sources(graph, v)
            ps = [pseudo_coordinate(graph, v, u) for u in src]
            ws = [gaussian_kernel_weights(p, self.mu, self.log_sigma)
                  for p in ps]
            denom = float(len(src))
            aggs = []
            for k in range(self.n_kernels):
                acc = [0.0] * self.in_dim
                for si, u in enumerate(src):
                    w = ws[si][k]
                    if w == 0.0:
                        continue
                    hu = H[u]
                    for j in range(self.in_dim):
                        acc[j] += w * hu[j]
                aggs.append([a / denom for a in acc])
            s = _matvec(self.W_self, H[v])
            t = [0.0] * self.out_dim
            for k in range(self.n_kernels):
                tk = _matvec(self.W_kernels[k], aggs[k])
                for i in range(self.out_dim):
                    t[i] += tk[i]
            pre.append([si + ti + bi for si, ti, bi in zip(s, t, self.b)])
            all_aggs.append(aggs)
            all_sources.append(src)
            all_p.append(ps)
            all_w.append(ws)
        cache = (H, all_aggs, all_sources, all_p, all_w, pre)
        return [_relu(p) for p in pre], cache

    def backward(self, d_out, cache):
        """Backprop one layer. Returns d_H, the gradient w.r.t.
        the input embeddings, and accumulates gradients for
        ``W_self``, every ``W_k``, ``b``, ``mu`` and
        ``log_sigma``. See the module docstring for the kernel
        gradient formulas."""
        H, all_aggs, all_sources, all_p, all_w, pre = cache
        n = len(all_aggs)
        d_pre = [
            [d * (1.0 if p > 0.0 else 0.0) for d, p in zip(d_out[v], pre[v])]
            for v in range(n)
        ]
        d_H = [[0.0] * self.in_dim for _ in range(n)]
        sigmas = [[math.exp(self.log_sigma[k][d])
                   for d in range(self.pseudo_dim)]
                  for k in range(self.n_kernels)]
        for v in range(n):
            dv = d_pre[v]
            if not any(dv):
                continue
            src = all_sources[v]
            denom = float(len(src))
            for i in range(self.out_dim):
                di = dv[i]
                if di == 0.0:
                    continue
                for j in range(self.in_dim):
                    self.gW_self[i][j] += di * H[v][j]
                    for k in range(self.n_kernels):
                        self.gW_kernels[k][i][j] += di * all_aggs[v][k][j]
                self.gb[i] += di
            d_self = _mat_t_vec(self.W_self, dv)
            for j in range(self.in_dim):
                d_H[v][j] += d_self[j]
            for k in range(self.n_kernels):
                d_agg = _mat_t_vec(self.W_kernels[k], dv)
                for si, u in enumerate(src):
                    w = all_w[v][si][k]
                    hu = H[u]
                    d_w = sum(d_agg[j] * hu[j]
                              for j in range(self.in_dim)) / denom
                    row = d_H[u]
                    scale_w = w / denom
                    for j in range(self.in_dim):
                        row[j] += scale_w * d_agg[j]
                    if d_w == 0.0 or w == 0.0:
                        continue
                    p = all_p[v][si]
                    for d in range(self.pseudo_dim):
                        diff = p[d] - self.mu[k][d]
                        sig = sigmas[k][d]
                        self.gmu[k][d] += d_w * w * diff / (sig * sig)
                        self.glog_sigma[k][d] += (
                            d_w * w * diff * diff / (sig * sig))
        return d_H

    def step(self, lr):
        for i in range(self.out_dim):
            for j in range(self.in_dim):
                self.W_self[i][j] -= lr * self.gW_self[i][j]
                for k in range(self.n_kernels):
                    self.W_kernels[k][i][j] -= lr * self.gW_kernels[k][i][j]
            self.b[i] -= lr * self.gb[i]
        for k in range(self.n_kernels):
            for d in range(self.pseudo_dim):
                self.mu[k][d] -= lr * self.gmu[k][d]
                self.log_sigma[k][d] -= lr * self.glog_sigma[k][d]

    def state_dict(self):
        return {
            "W_self": copy.deepcopy(self.W_self),
            "W_kernels": copy.deepcopy(self.W_kernels),
            "b": copy.deepcopy(self.b),
            "mu": copy.deepcopy(self.mu),
            "log_sigma": copy.deepcopy(self.log_sigma),
        }

    def load_state_dict(self, state):
        self.W_self = copy.deepcopy(state["W_self"])
        self.W_kernels = copy.deepcopy(state["W_kernels"])
        self.b = copy.deepcopy(state["b"])
        self.mu = copy.deepcopy(state["mu"])
        self.log_sigma = copy.deepcopy(state["log_sigma"])
        self.zero_grad()


class GraphGMM:
    """Two-layer MoNet / GMMConv for binary node classification.

    Full-graph forward (no sampling), linear plus sigmoid
    output head, weighted BCE loss like :class:`GraphSAGE`.
    """

    def __init__(self, in_dim, hidden_dim=16, n_kernels=4, lr=0.5,
                 seed=0):
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if n_kernels <= 0:
            raise ValueError("n_kernels must be positive")
        self.rng = random.Random(seed)
        self.hidden_dim = hidden_dim
        self.n_kernels = n_kernels
        self.lr = lr
        self.layer1 = GMMConvLayer(in_dim, hidden_dim, self.rng,
                                   n_kernels=n_kernels)
        self.layer2 = GMMConvLayer(hidden_dim, hidden_dim, self.rng,
                                   n_kernels=n_kernels)
        scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [self.rng.uniform(-scale, scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.gw_out = [0.0] * hidden_dim
        self.gb_out = 0.0

    def forward(self, graph, targets):
        h1, cache1 = self.layer1.forward(graph, graph.features)
        h2, cache2 = self.layer2.forward(graph, h1)
        probs = {}
        for v in targets:
            z = sum(w * h for w, h in zip(self.w_out, h2[v])) + self.b_out
            probs[v] = _sigmoid(z)
        cache = {"h1": h1, "cache1": cache1, "h2": h2,
                 "cache2": cache2, "targets": list(targets)}
        return probs, cache

    def predict(self, graph, targets):
        probs, _ = self.forward(graph, targets)
        return probs

    def kernel_weights(self, graph, v):
        """First layer's kernel weights for ``v``: one row per
        source (itself first, then its neighbours), one weight
        per kernel, read back from the current ``mu`` and
        ``log_sigma``."""
        rows = []
        for u in self.layer1.sources(graph, v):
            p = pseudo_coordinate(graph, v, u)
            rows.append(gaussian_kernel_weights(
                p, self.layer1.mu, self.layer1.log_sigma))
        return rows

    def train_batch(self, graph, targets, labels, pos_weight=1.0):
        """One full-batch SGD step scored on ``targets``. Returns
        mean weighted BCE loss."""
        self.layer1.zero_grad()
        self.layer2.zero_grad()
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0
        probs, cache = self.forward(graph, targets)
        h2 = cache["h2"]
        B = len(targets)
        weights = {v: (pos_weight if labels[v] == 1 else 1.0)
                   for v in targets}
        loss = sum(weights[v] * _bce(probs[v], labels[v])
                   for v in targets) / B
        dh2 = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            d_logit = weights[v] * (probs[v] - labels[v]) / B
            for j in range(self.hidden_dim):
                self.gw_out[j] += d_logit * h2[v][j]
                dh2[v][j] = d_logit * self.w_out[j]
            self.gb_out += d_logit
        dh1 = self.layer2.backward(dh2, cache["cache2"])
        self.layer1.backward(dh1, cache["cache1"])
        self.layer1.step(self.lr)
        self.layer2.step(self.lr)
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

    def load_state_dict(self, state):
        self.layer1.load_state_dict(state["layer1"])
        self.layer2.load_state_dict(state["layer2"])
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
