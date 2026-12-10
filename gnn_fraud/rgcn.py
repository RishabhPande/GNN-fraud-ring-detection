"""Relational GCN with basis decomposition (Schlichtkrull et al., 2018).

The repo already has a relational GraphSAGE (``rsage.py``): every
relation gets its own full message matrix, and neighbours are sampled.
An R-GCN makes two different choices, and both are the point here:

1. **Normalised sum, not a sampled mean over a mini-batch.** For node
   ``v`` and relation ``r`` the message is
   ``(1 / |N_r(v)|) * W_r @ sum_{u in N_r(v)} h_u`` over the *full*
   neighbourhood, with a separate self matrix ``W_0[t]`` per node
   type ``t``. The layer is a full-graph operator, like the GCN.

2. **Basis decomposition of the relation matrices.** Instead of one
   free matrix per relation, each relation matrix is a learned
   combination of a small set of shared basis matrices::

       W_r = sum_b a[r][b] * V_b^{(type of r's neighbours)}

   Bases are shared per neighbour type (relations whose neighbours
   are accounts share account-input bases, and so on), so a relation
   with few edges borrows statistical strength from the others, and
   the number of relation parameters drops from
   ``|R| * out * in`` free entries to ``B * out * in`` basis entries
   plus ``|R| * B`` coefficients. ``relation_matrix(layer, r)``
   materialises ``W_r`` so the effective matrix is always readable,
   and ``num_bases`` equal to the number of relations sharing a type
   recovers per-relation freedom in the limit.

Two layers, sigmoid head over accounts only, full backprop through
the basis coefficients and the bases themselves (numeric-gradient
checked end to end). Pure stdlib, like the rest of this repo.
"""

from __future__ import annotations

import copy
import math
import random

from gnn_fraud.hetero import RELATION_NBR_TYPE, RELATIONS


def _matvec(W, x):
    return [sum(w * xi for w, xi in zip(row, x)) for row in W]


def _mat_t_vec(W, v):
    return [sum(W[r][c] * v[r] for r in range(len(W))) for c in range(len(W[0]))]


def _sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _bce(p, y):
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


def _init_matrix(out_dim, in_dim, rng):
    scale = math.sqrt(2.0 / (in_dim + out_dim))
    return [[rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(out_dim)]


def _zero_matrix(out_dim, in_dim):
    return [[0.0] * in_dim for _ in range(out_dim)]


def relation_matrix(layer, r):
    """Materialise relation ``r``'s effective matrix ``sum_b a[r][b] V_b``."""
    nbr_type = RELATION_NBR_TYPE[r]
    bases = layer.bases[nbr_type]
    coeffs = layer.coeff[r]
    out_dim, in_dim = layer.out_dim, layer.in_dims[nbr_type]
    W = _zero_matrix(out_dim, in_dim)
    for b, V in enumerate(bases):
        a = coeffs[b]
        if a == 0.0:
            continue
        for i in range(out_dim):
            for j in range(in_dim):
                W[i][j] += a * V[i][j]
    return W


class RGCNLayer:
    """One R-GCN layer: per-type self matrices plus basis-decomposed
    relation matrices over full, per-relation-normalised neighbourhoods."""

    def __init__(self, in_dims, out_dim, num_bases, rng):
        if num_bases < 1:
            raise ValueError("num_bases must be positive")
        self.in_dims = dict(in_dims)
        self.out_dim = out_dim
        self.num_bases = num_bases
        self.W_self = {t: _init_matrix(out_dim, d, rng)
                       for t, d in in_dims.items()}
        # One basis set per neighbour type that actually occurs.
        nbr_types = sorted({RELATION_NBR_TYPE[r] for r in RELATIONS})
        self.bases = {t: [_init_matrix(out_dim, in_dims[t], rng)
                          for _ in range(num_bases)] for t in nbr_types}
        # Coefficients start as a near-identity spread so each relation
        # begins close to a distinct basis direction where possible.
        self.coeff = {}
        for idx, r in enumerate(RELATIONS):
            row = [0.1] * num_bases
            row[idx % num_bases] = 1.0
            self.coeff[r] = row
        self.b = [0.0] * out_dim
        self.zero_grad()

    def zero_grad(self):
        self.gW_self = {t: _zero_matrix(self.out_dim, d)
                        for t, d in self.in_dims.items()}
        self.gbases = {t: [_zero_matrix(self.out_dim, self.in_dims[t])
                           for _ in range(self.num_bases)]
                       for t in self.bases}
        self.gcoeff = {r: [0.0] * self.num_bases for r in RELATIONS}
        self.gb = [0.0] * self.out_dim

    def forward(self, graph, H):
        """Full-graph forward. ``H`` is a list of input vectors per node.
        Returns (out list, cache)."""
        n = graph.n
        # Per node/relation normalised neighbour sums.
        sums = []
        for v in range(n):
            per_rel = {}
            for r in RELATIONS:
                nbrs = graph.rel_neighbors(v, r)
                dim = self.in_dims[RELATION_NBR_TYPE[r]]
                if not nbrs:
                    per_rel[r] = ([0.0] * dim, 0)
                else:
                    acc = [0.0] * dim
                    for u in nbrs:
                        for j in range(dim):
                            acc[j] += H[u][j]
                    per_rel[r] = (acc, len(nbrs))
            sums.append(per_rel)
        out, pres = [], []
        Wr = {r: relation_matrix(self, r) for r in RELATIONS}
        for v in range(n):
            t = graph.node_type[v]
            pre = _matvec(self.W_self[t], H[v])
            for r in RELATIONS:
                acc, cnt = sums[v][r]
                if cnt:
                    msg = _matvec(Wr[r], acc)
                    for i in range(self.out_dim):
                        pre[i] += msg[i] / cnt
            for i in range(self.out_dim):
                pre[i] += self.b[i]
            pres.append(pre)
            out.append([x if x > 0.0 else 0.0 for x in pre])
        cache = {"H": H, "sums": sums, "pres": pres, "Wr": Wr}
        return out, cache

    def backward(self, graph, d_out, cache):
        """Backprop a full-graph gradient. Returns dH (per-node input
        gradients) and accumulates parameter gradients."""
        H, sums, pres, Wr = cache["H"], cache["sums"], cache["pres"], cache["Wr"]
        n = graph.n
        dH = [[0.0] * self.in_dims[graph.node_type[v]] for v in range(n)]
        # Effective relation-matrix gradients, accumulated first.
        gWr = {r: _zero_matrix(self.out_dim,
                               self.in_dims[RELATION_NBR_TYPE[r]])
               for r in RELATIONS}
        for v in range(n):
            t = graph.node_type[v]
            d_pre = [d * (1.0 if p > 0.0 else 0.0)
                     for d, p in zip(d_out[v], pres[v])]
            if all(d == 0.0 for d in d_pre):
                continue
            for i in range(self.out_dim):
                self.gb[i] += d_pre[i]
                for j in range(self.in_dims[t]):
                    self.gW_self[t][i][j] += d_pre[i] * H[v][j]
            dh_self = _mat_t_vec(self.W_self[t], d_pre)
            for j in range(len(dh_self)):
                dH[v][j] += dh_self[j]
            for r in RELATIONS:
                acc, cnt = sums[v][r]
                if not cnt:
                    continue
                dim = self.in_dims[RELATION_NBR_TYPE[r]]
                scaled = [d / cnt for d in d_pre]
                for i in range(self.out_dim):
                    for j in range(dim):
                        gWr[r][i][j] += scaled[i] * acc[j]
                d_acc = _mat_t_vec(Wr[r], scaled)
                for u in graph.rel_neighbors(v, r):
                    for j in range(dim):
                        dH[u][j] += d_acc[j]
        # Split each effective gradient into basis and coefficient grads:
        # W_r = sum_b a_rb V_b  ->  dV_b += a_rb * gW_r, da_rb = <gW_r, V_b>.
        for r in RELATIONS:
            t = RELATION_NBR_TYPE[r]
            for b in range(self.num_bases):
                V = self.bases[t][b]
                a = self.coeff[r][b]
                gV = self.gbases[t][b]
                dot = 0.0
                for i in range(self.out_dim):
                    for j in range(self.in_dims[t]):
                        gV[i][j] += a * gWr[r][i][j]
                        dot += gWr[r][i][j] * V[i][j]
                self.gcoeff[r][b] += dot
        return dH

    def step(self, lr):
        for t, W in self.W_self.items():
            gW = self.gW_self[t]
            for i in range(self.out_dim):
                for j in range(self.in_dims[t]):
                    W[i][j] -= lr * gW[i][j]
        for t, blist in self.bases.items():
            for b, V in enumerate(blist):
                gV = self.gbases[t][b]
                for i in range(self.out_dim):
                    for j in range(self.in_dims[t]):
                        V[i][j] -= lr * gV[i][j]
        for r in RELATIONS:
            for b in range(self.num_bases):
                self.coeff[r][b] -= lr * self.gcoeff[r][b]
        for i in range(self.out_dim):
            self.b[i] -= lr * self.gb[i]

    def state_dict(self):
        return {"W_self": copy.deepcopy(self.W_self),
                "bases": copy.deepcopy(self.bases),
                "coeff": copy.deepcopy(self.coeff),
                "b": copy.deepcopy(self.b)}

    def load_state_dict(self, state):
        self.W_self = copy.deepcopy(state["W_self"])
        self.bases = copy.deepcopy(state["bases"])
        self.coeff = copy.deepcopy(state["coeff"])
        self.b = copy.deepcopy(state["b"])
        self.zero_grad()


class RelationalGCN:
    """Two-layer R-GCN with basis decomposition, accounts scored only."""

    def __init__(self, type_dims, hidden_dim=8, num_bases=2, lr=0.1, seed=0):
        self.rng = random.Random(seed)
        self.hidden_dim = hidden_dim
        self.num_bases = num_bases
        self.lr = lr
        self.layer1 = RGCNLayer(type_dims, hidden_dim, num_bases, self.rng)
        hidden_dims = {t: hidden_dim for t in type_dims}
        self.layer2 = RGCNLayer(hidden_dims, hidden_dim, num_bases, self.rng)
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
        return probs, {"h1": h1, "h2": h2, "cache1": cache1,
                       "cache2": cache2, "targets": list(targets)}

    def predict(self, graph, targets):
        probs, _ = self.forward(graph, targets)
        return probs

    def train_batch(self, graph, targets, labels, pos_weight=1.0):
        self.layer1.zero_grad()
        self.layer2.zero_grad()
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0
        probs, cache = self.forward(graph, targets)
        B = len(targets)
        weights = {v: (pos_weight if labels[v] == 1 else 1.0) for v in targets}
        loss = sum(weights[v] * _bce(probs[v], labels[v])
                   for v in targets) / B
        dh2 = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            d_logit = weights[v] * (probs[v] - labels[v]) / B
            for j in range(self.hidden_dim):
                self.gw_out[j] += d_logit * cache["h2"][v][j]
            self.gb_out += d_logit
            dh2[v] = [d_logit * w for w in self.w_out]
        dh1 = self.layer2.backward(graph, dh2, cache["cache2"])
        self.layer1.backward(graph, dh1, cache["cache1"])
        self.layer1.step(self.lr)
        self.layer2.step(self.lr)
        for j in range(self.hidden_dim):
            self.w_out[j] -= self.lr * self.gw_out[j]
        self.b_out -= self.lr * self.gb_out
        return loss

    def state_dict(self):
        return {"layer1": self.layer1.state_dict(),
                "layer2": self.layer2.state_dict(),
                "w_out": copy.deepcopy(self.w_out), "b_out": self.b_out}

    def load_state_dict(self, state):
        self.layer1.load_state_dict(state["layer1"])
        self.layer2.load_state_dict(state["layer2"])
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
