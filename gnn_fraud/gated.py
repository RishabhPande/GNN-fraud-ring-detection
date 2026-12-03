"""GatedGCN: edge-gated graph convolution (Bresson and Laurent,
2017), from scratch.

Layer update (one layer, all nodes at once)::

    eta_vu  = sigmoid(w_gate . [h_v || h_u] + b_gate)
    pre_v   = W_self @ h_v + sum_{u in N(v)} eta_vu * (W_neigh @ h_u) + b
    h'_v    = relu(pre_v)            (+ h_v first if in_dim == out_dim)

Three things make this different from the attention models here:

* **The gate is a sigmoid, not a softmax.** GAT and TransformerConv
  force a node's incoming weights to sum to 1, so listening harder
  to one counterparty means listening less to another. A gate is
  independent per edge: a node can open every gate (take the whole
  neighborhood at full weight) or close every gate (ignore the
  wiring entirely). On a fraud ring that is the natural unit: the
  question per flow is "is this counterparty's message worth
  taking", not "which single counterparty wins".
* **The gate reads the pair, the message reads the source.** The
  scalar eta_vu is computed from the concatenation of both
  endpoints, while the vector it scales is a transform of the
  source alone, so the layer can learn "take messages from
  accounts that look like X when I look like Y" without the
  message itself depending on the target.
* **A residual where the shapes allow it.** When in_dim equals
  out_dim the layer adds its input before the ReLU, the paper's
  residual wiring; the first layer (features to hidden) has no
  residual because the shapes differ.

At b_gate very negative every gate closes and the layer degrades
to a per-node linear map (W_self only); at w_gate zero every gate
is the constant sigmoid(b_gate) and the layer is a scaled
GraphConv neighbour sum. Full backprop through the gates into both
endpoints of every edge (numeric-gradient-checked at the layer,
including the input gradient, and end to end, including w_gate and
b_gate off their inits). All linear algebra is hand-rolled
lists-of-floats - no numpy, no torch.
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


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _bce(p, y):
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def edge_gate(layer, h_v, h_u):
    """The scalar gate one directed edge would get: sigmoid of the
    gate vector over the concatenated endpoint states."""
    s = layer.b_gate
    for j, x in enumerate(h_v):
        s += layer.w_gate[j] * x
    for j, x in enumerate(h_u):
        s += layer.w_gate[layer.in_dim + j] * x
    return _sigmoid(s)


def gate_weights(layer, graph, H, v):
    """{neighbour: gate} for node v under `layer` on states H,
    neighbours in sorted order. An isolated node returns {}."""
    return {u: edge_gate(layer, H[v], H[u]) for u in graph.neighbors(v)}


class GatedLayer:
    """Single gated convolution layer over the whole graph."""

    def __init__(self, in_dim, out_dim, rng):
        scale = math.sqrt(2.0 / (in_dim + out_dim))
        gscale = math.sqrt(1.0 / (2 * in_dim))
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.residual = in_dim == out_dim
        self.W_self = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.W_neigh = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(out_dim)
        ]
        self.w_gate = [rng.uniform(-gscale, gscale)
                       for _ in range(2 * in_dim)]
        self.b_gate = 0.0
        self.b = [0.0] * out_dim
        self.zero_grad()

    def zero_grad(self):
        self.gW_self = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.gW_neigh = [[0.0] * self.in_dim for _ in range(self.out_dim)]
        self.gw_gate = [0.0] * (2 * self.in_dim)
        self.gb_gate = 0.0
        self.gb = [0.0] * self.out_dim

    def forward(self, graph, H):
        nbrs = [graph.neighbors(v) for v in range(graph.n)]
        neigh_t = [_matvec(self.W_neigh, H[v]) for v in range(graph.n)]
        gates = {}
        pre = []
        out = []
        for v in range(graph.n):
            acc = _matvec(self.W_self, H[v])
            for u in nbrs[v]:
                eta = edge_gate(self, H[v], H[u])
                gates[(v, u)] = eta
                tu = neigh_t[u]
                for i in range(self.out_dim):
                    acc[i] += eta * tu[i]
            for i in range(self.out_dim):
                acc[i] += self.b[i]
                if self.residual:
                    acc[i] += H[v][i]
            pre.append(acc)
            out.append([x if x > 0.0 else 0.0 for x in acc])
        return out, (H, nbrs, gates, pre)

    def backward(self, d_out, cache):
        H, nbrs, gates, pre = cache
        n = len(H)
        d_pre = [
            [d * (1.0 if p > 0.0 else 0.0) for d, p in zip(d_out[v], pre[v])]
            for v in range(n)
        ]
        neigh_t = [_matvec(self.W_neigh, H[v]) for v in range(n)]
        d_H = [[0.0] * self.in_dim for _ in range(n)]
        for v in range(n):
            dv = d_pre[v]
            if any(dv):
                for i in range(self.out_dim):
                    di = dv[i]
                    if di == 0.0:
                        continue
                    for j in range(self.in_dim):
                        self.gW_self[i][j] += di * H[v][j]
                    self.gb[i] += di
                back = _mat_t_vec(self.W_self, dv)
                for j in range(self.in_dim):
                    d_H[v][j] += back[j]
                if self.residual:
                    for j in range(self.in_dim):
                        d_H[v][j] += dv[j]
            for u in nbrs[v]:
                eta = gates[(v, u)]
                tu = neigh_t[u]
                d_eta = sum(dv[i] * tu[i] for i in range(self.out_dim))
                if d_eta == 0.0 and not any(dv):
                    continue
                # Message path: d_t = eta * d_pre_v into W_neigh and h_u.
                d_t = [eta * dv[i] for i in range(self.out_dim)]
                if any(d_t):
                    for i in range(self.out_dim):
                        di = d_t[i]
                        if di == 0.0:
                            continue
                        for j in range(self.in_dim):
                            self.gW_neigh[i][j] += di * H[u][j]
                    back_u = _mat_t_vec(self.W_neigh, d_t)
                    for j in range(self.in_dim):
                        d_H[u][j] += back_u[j]
                # Gate path: ds flows into w_gate, b_gate, and both
                # endpoint states.
                ds = d_eta * eta * (1.0 - eta)
                if ds == 0.0:
                    continue
                for j in range(self.in_dim):
                    self.gw_gate[j] += ds * H[v][j]
                    self.gw_gate[self.in_dim + j] += ds * H[u][j]
                    d_H[v][j] += ds * self.w_gate[j]
                    d_H[u][j] += ds * self.w_gate[self.in_dim + j]
                self.gb_gate += ds
        return d_H

    def step(self, lr):
        for i in range(self.out_dim):
            for j in range(self.in_dim):
                self.W_self[i][j] -= lr * self.gW_self[i][j]
                self.W_neigh[i][j] -= lr * self.gW_neigh[i][j]
            self.b[i] -= lr * self.gb[i]
        for j in range(2 * self.in_dim):
            self.w_gate[j] -= lr * self.gw_gate[j]
        self.b_gate -= lr * self.gb_gate

    def state_dict(self):
        return {
            "W_self": copy.deepcopy(self.W_self),
            "W_neigh": copy.deepcopy(self.W_neigh),
            "w_gate": copy.deepcopy(self.w_gate),
            "b_gate": self.b_gate,
            "b": copy.deepcopy(self.b),
        }

    def load_state_dict(self, state):
        self.W_self = copy.deepcopy(state["W_self"])
        self.W_neigh = copy.deepcopy(state["W_neigh"])
        self.w_gate = copy.deepcopy(state["w_gate"])
        self.b_gate = state["b_gate"]
        self.b = copy.deepcopy(state["b"])
        self.zero_grad()


class GraphGatedGCN:
    """Two-layer GatedGCN for binary node classification."""

    def __init__(self, in_dim, hidden_dim=16, lr=0.1, seed=0):
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.rng = random.Random(seed)
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.layer1 = GatedLayer(in_dim, hidden_dim, self.rng)
        self.layer2 = GatedLayer(hidden_dim, hidden_dim, self.rng)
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

    def gate_weights(self, graph, v):
        """First-layer {neighbour: gate} for node v on raw features."""
        return gate_weights(self.layer1, graph, graph.features, v)

    def train_batch(self, graph, targets, labels, pos_weight=1.0):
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
