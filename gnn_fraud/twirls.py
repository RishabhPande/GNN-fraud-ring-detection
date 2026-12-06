"""TWIRLS-style energy propagation (Yang et al., 2021), from
scratch, in a simplified gradient-descent form.

Most propagation models in this repo pick a fixed filter:
APPNP fixes PageRank coefficients, GPR-GNN learns them, S2GC
averages the powers, Elastic thresholds the disagreement.
TWIRLS starts from a different question: what energy should
the final states minimise? The energy here is the one the
paper builds on, a fidelity term that keeps each node near
its encoded state plus a Dirichlet term that penalises
disagreement across edges::

    E(H) = sum_v ||h_v - h0_v||^2
         + lam * sum_{(u, v) in E} ||h_u / sqrt(d_u)
                                     - h_v / sqrt(d_v)||^2

and propagation is plain gradient descent on that energy.
One step, with ``S = D^{-1/2} A D^{-1/2}`` the no-self-loop
symmetric normalisation and ``D_op = I - S`` the normalised
Laplacian acting on non-isolated nodes::

    H^(0)_v = relu(W1 @ x_v + b1)              (MLP encoder)
    H'       = H - step * ((H - H^(0)) + lam * D_op H)
    logit    = w_out . H'_v + b_out            (after `steps`)

The fidelity gradient pulls a node back toward what its own
features said, the Dirichlet gradient pulls it toward its
neighbours, and the step size trades the two off at a fixed
rate instead of teleporting with a fixed coefficient the way
APPNP does. An isolated node has no Dirichlet term at all:
its step is pure fidelity descent, so it keeps its encoded
state exactly, which the tests pin.

The propagation carries no learned parameters: ``step_size``
and ``lam`` are hyperparameters, so only the encoder and the
head train, and the backward pass is the same symmetric
operator applied to the output gradient, plus the fidelity
injection each step sends into the encoder. Stability needs
the step to stay inside the energy's curvature: the tests
use the default ``step_size = 0.5, lam = 1.0``, where one
step on a two-node graph lands exactly on the mean.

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


def _norm_weights_no_self(graph) -> list[list[tuple[int, float]]]:
    """``S = D^{-1/2} A D^{-1/2}`` without self-loops. An
    isolated node gets an empty row: it has no Dirichlet term,
    and the fidelity term alone governs its step."""
    d = [graph.degree(v) for v in range(graph.n)]
    weights: list[list[tuple[int, float]]] = []
    for v in range(graph.n):
        row = []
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


def _apply_D(weights, H, n: int) -> list[list[float]]:
    """The normalised Laplacian action ``(I - S) H`` on
    non-isolated nodes, and exactly zero on isolated nodes
    (no edges, no disagreement to penalise). Symmetric, so
    the backward pass reuses it unchanged."""
    SH = _apply_S(weights, H, n)
    out = []
    for v in range(n):
        if not weights[v]:
            out.append([0.0] * len(H[v]))
        else:
            out.append([H[v][j] - SH[v][j] for j in range(len(H[v]))])
    return out


def twirls_step(graph, H, H0, step_size: float = 0.5,
                lam: float = 1.0, weights=None):
    """Apply one energy-descent step to every node:
    ``H - step * ((H - H0) + lam * (I - S) H)``. Returns the
    new states."""
    if not (0.0 < step_size <= 1.0):
        raise ValueError("step_size must lie in (0, 1]")
    if lam < 0:
        raise ValueError("lam must be non-negative")
    if len(H) != graph.n or len(H0) != graph.n:
        raise ValueError("H and H0 must have one row per node")
    if any(len(row) != len(H0[0]) for row in H):
        raise ValueError("H and H0 must share a hidden width")
    if weights is None:
        weights = _norm_weights_no_self(graph)
    D = _apply_D(weights, H, graph.n)
    out = []
    for v in range(graph.n):
        row = []
        for j in range(len(H[v])):
            grad = (H[v][j] - H0[v][j]) + lam * D[v][j]
            row.append(H[v][j] - step_size * grad)
        out.append(row)
    return out


def energy_propagation(graph, h0, steps: int, step_size: float = 0.5,
                       lam: float = 1.0):
    """Run ``steps`` energy-descent steps from ``h0`` and
    return the final states. ``steps = 0`` returns a copy of
    ``h0``: the model degrades exactly to its encoder."""
    if steps < 0:
        raise ValueError("steps must be non-negative")
    if len(h0) != graph.n:
        raise ValueError("h0 must have one row per node")
    H = [list(row) for row in h0]
    weights = _norm_weights_no_self(graph)
    for _ in range(steps):
        H = twirls_step(graph, H, h0, step_size=step_size,
                        lam=lam, weights=weights)
    return H


class TWIRLS:
    """TWIRLS-style model: an MLP encoder, ``steps`` gradient
    steps on the fidelity-plus-Dirichlet energy, and a linear
    head. The propagation carries no parameters of its own:
    ``step_size`` and ``lam`` are hyperparameters, so only the
    encoder and the head train. ``predict`` matches the other
    models' interface, so the shared training protocol applies
    unchanged."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        steps: int = 3,
        lr: float = 0.5,
        seed: int = 0,
        step_size: float = 0.5,
        lam: float = 1.0,
    ):
        if steps < 0:
            raise ValueError("steps must be non-negative")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if not (0.0 < step_size <= 1.0):
            raise ValueError("step_size must lie in (0, 1]")
        if lam < 0:
            raise ValueError("lam must be non-negative")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.steps = steps
        self.lr = lr
        self.step_size = step_size
        self.lam = lam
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
        weights = _norm_weights_no_self(graph)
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
        H = energy_propagation(graph, H0, self.steps,
                               step_size=self.step_size, lam=self.lam)
        probs: dict[int, float] = {}
        for v in targets:
            logit = (sum(w * zj for w, zj in zip(self.w_out, H[v]))
                     + self.b_out)
            probs[v] = _sigmoid(logit)
        cache = {
            "weights": weights,
            "pre1": pre1,
            "H0": H0,
            "H_final": H,
            "targets": list(targets),
        }
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    # -- training step -----------------------------------------------------

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        """One SGD step on ``targets``. Returns mean weighted
        BCE loss. Each propagation step is the symmetric linear
        map ``I - step * I - step * lam * (I - S)`` plus the
        fidelity injection ``step * H0``, so the backward pass
        applies the same map to the gradient in reverse and
        accumulates ``step * dH`` into the encoder gradient at
        every step. ``lr = 0.0`` accumulates gradients without
        moving the weights, which the numeric gradient check
        relies on."""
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

        d_H0 = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for _ in range(self.steps):
            # Fidelity injection for this step.
            for v in range(graph.n):
                for j in range(self.hidden_dim):
                    d_H0[v][j] += self.step_size * d_H[v][j]
            # Adjoint of the step map (symmetric, so itself).
            Dd = _apply_D(weights, d_H, graph.n)
            d_H = [[d_H[v][j] - self.step_size * d_H[v][j]
                    - self.step_size * self.lam * Dd[v][j]
                    for j in range(self.hidden_dim)]
                   for v in range(graph.n)]
        # The chain starts at H = H0 itself.
        for v in range(graph.n):
            for j in range(self.hidden_dim):
                d_H0[v][j] += d_H[v][j]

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
