"""Anti-Symmetric Deep Graph Network (ADGN, Gravina et al.,
2023), from scratch, in a simplified form.

Most propagation in this repo is dissipative by design: every
step mixes a node toward its neighbours, so stacking steps
eventually washes every state into the same vector, the
oversmoothing the PairNorm and GCNII entries fight from other
angles. ADGN takes the opposite route. It writes propagation
as a discretized ordinary differential equation whose linear
part is anti-symmetric, and an anti-symmetric operator is
non-dissipative: it rotates state instead of shrinking it, so
information can travel many steps without decaying::

    H^(0)_v = relu(W1 @ x_v + b1)              (MLP encoder)
    K        = W - W^T                         (anti-symmetric)
    A        = S_hat H                         (neighbour mix)
    U        = A @ K^T - gamma * H
    H'       = H + eps * tanh(U)
    logit    = w_out . H'_v + b_out            (after `steps`)

    S_hat = D_hat^{-1/2} (A + I) D_hat^{-1/2}

the self-looped symmetric normalization the GCN family uses,
so the operator is symmetric and its backward pass is itself.
One matrix ``W`` is shared across every step, the way ARMA
shares its recurrent weight: the steps are time steps of one
dynamical system, not separate layers.

Two extremes pin the design down. At ``W = 0`` and
``gamma = 0`` the update is exactly zero and every step is the
identity: the model degrades to the encoder plus head, an MLP
over raw features with a graph-shaped no-op in the middle. At
``W = 0`` with ``gamma > 0`` the update is
``eps * tanh(-gamma * H)``, a bounded pull back toward zero
that touches no neighbour at all, so any ranking above the
MLP's in that setting is an artifact and the tests pin the
identity case instead. The anti-symmetry itself is exact, not
approximate: ``antisymmetric_part(W)`` has a zero diagonal and
``K + K^T`` is zero to floating point, for any ``W`` at all.

The honest limitation: the non-dissipative guarantee belongs
to the continuous ODE and to the linear part of this
discretization. The tanh, the encoder, and a finite step size
``eps`` all bend it, so treat the guarantee the way this repo
treats the other papers' guarantees: as the reason the
mechanism is worth testing here, not as a promise about this
graph. ``step_displacement(graph, v)`` reads back how far each
step actually moved a node's state, which is the empirical
version of the same question.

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


def _norm_weights_self_loop(graph) -> list[list[tuple[int, float]]]:
    d = [graph.degree(v) + 1 for v in range(graph.n)]
    weights: list[list[tuple[int, float]]] = []
    for v in range(graph.n):
        row = [(v, 1.0 / d[v])]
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


def antisymmetric_part(W) -> list[list[float]]:
    """The anti-symmetric part of a square matrix,
    ``K = W - W^T``. ``K[i][i]`` is exactly 0 and
    ``K[i][j]`` is exactly ``-K[j][i]``, for any ``W``."""
    n = len(W)
    if any(len(row) != n for row in W):
        raise ValueError("W must be square")
    return [[W[i][j] - W[j][i] for j in range(n)] for i in range(n)]


def adgn_step(graph, H, W, step_size: float = 0.5,
              gamma: float = 0.1, weights=None):
    """Apply one anti-symmetric propagation step to every
    node. Returns ``(H_new, A, Y)`` where ``A`` is the
    neighbour mix ``S_hat H`` and ``Y`` is the tanh update
    before the ``step_size`` scaling, so
    ``H_new = H + step_size * Y`` exactly."""
    if step_size <= 0:
        raise ValueError("step_size must be positive")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if len(H) != graph.n:
        raise ValueError("H must have one row per node")
    width = len(H[0])
    K = antisymmetric_part(W)
    if len(K) != width:
        raise ValueError("W must be hidden width by hidden width")
    if weights is None:
        weights = _norm_weights_self_loop(graph)
    A = _apply_S(weights, H, graph.n)
    out = []
    Y = []
    for v in range(graph.n):
        row = []
        y_row = []
        for i in range(width):
            u = (sum(A[v][j] * K[i][j] for j in range(width))
                 - gamma * H[v][i])
            y = math.tanh(u)
            y_row.append(y)
            row.append(H[v][i] + step_size * y)
        out.append(row)
        Y.append(y_row)
    return out, A, Y


class AntiSymmetricGNN:
    """ADGN: an MLP encoder, ``steps`` anti-symmetric
    propagation steps sharing one matrix ``W`` (only its
    anti-symmetric part ``W - W^T`` acts), and a linear head.
    ``predict`` matches the other models' interface, so the
    shared training protocol applies."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        steps: int = 3,
        lr: float = 0.5,
        seed: int = 0,
        step_size: float = 0.5,
        gamma: float = 0.1,
    ):
        if steps <= 0:
            raise ValueError("steps must be positive")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if step_size <= 0:
            raise ValueError("step_size must be positive")
        if gamma < 0:
            raise ValueError("gamma must be non-negative")
        rng = random.Random(seed)
        scale = math.sqrt(2.0 / (in_dim + hidden_dim))
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.steps = steps
        self.lr = lr
        self.step_size = step_size
        self.gamma = gamma
        self.W1 = [
            [rng.uniform(-scale, scale) for _ in range(in_dim)]
            for _ in range(hidden_dim)
        ]
        self.b1 = [0.0] * hidden_dim
        w_scale = math.sqrt(1.0 / hidden_dim)
        self.W = [
            [rng.uniform(-w_scale, w_scale) for _ in range(hidden_dim)]
            for _ in range(hidden_dim)
        ]
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.zero_grad()

    def zero_grad(self) -> None:
        self.gW1 = [[0.0] * self.in_dim for _ in range(self.hidden_dim)]
        self.gb1 = [0.0] * self.hidden_dim
        self.gW = [[0.0] * self.hidden_dim for _ in range(self.hidden_dim)]
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

    # -- forward ----------------------------------------------------------

    def forward(self, graph, targets: list[int]):
        weights = _norm_weights_self_loop(graph)
        pre1 = []
        H = []
        for v in range(graph.n):
            x = graph.features[v]
            pre = [
                sum(w * xi for w, xi in zip(row, x)) + b
                for row, b in zip(self.W1, self.b1)
            ]
            pre1.append(pre)
            H.append([p if p > 0.0 else 0.0 for p in pre])
        step_cache = []
        for _ in range(self.steps):
            H_new, A, Y = adgn_step(
                graph, H, self.W, step_size=self.step_size,
                gamma=self.gamma, weights=weights)
            step_cache.append({"H_in": H, "A": A, "Y": Y})
            H = H_new
        probs: dict[int, float] = {}
        for v in targets:
            logit = (sum(w * zj for w, zj in zip(self.w_out, H[v]))
                     + self.b_out)
            probs[v] = _sigmoid(logit)
        cache = {
            "weights": weights,
            "pre1": pre1,
            "steps": step_cache,
            "H_final": H,
            "targets": list(targets),
        }
        return probs, cache

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    def step_displacement(self, graph, v: int):
        """Per step, the Euclidean norm of the update that
        step applied to node ``v``'s state. Zero at every step
        means the propagation never moved the node, the
        identity case the tests pin at ``W = 0, gamma = 0``;
        a displacement that stays level across steps, instead
        of decaying the way a dissipative mix decays, is the
        empirical signature the anti-symmetry is for."""
        if not (0 <= v < graph.n):
            raise IndexError(f"node id out of range: {v}")
        _, cache = self.forward(graph, [v])
        out = []
        for step in cache["steps"]:
            y = step["Y"][v]
            out.append(self.step_size
                       * math.sqrt(sum(t * t for t in y)))
        return out

    # -- training step -----------------------------------------------------

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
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

        K = antisymmetric_part(self.W)
        d_K = [[0.0] * self.hidden_dim for _ in range(self.hidden_dim)]

        # Backward through the steps, in reverse. One step is
        # H' = H + eps * tanh(A @ K^T - gamma * H), A = S H:
        #   dU = eps * dH' * (1 - Y^2)
        #   dK += dU^T @ A
        #   dA = dU @ K
        #   dH = dH' - gamma * dU + S @ dA   (S is symmetric)
        for s in reversed(range(self.steps)):
            step = cache["steps"][s]
            A = step["A"]
            Y = step["Y"]
            d_U = [[self.step_size * d_H[v][i] * (1.0 - Y[v][i] ** 2)
                    for i in range(self.hidden_dim)]
                   for v in range(graph.n)]
            for i in range(self.hidden_dim):
                for j in range(self.hidden_dim):
                    d_K[i][j] += sum(d_U[v][i] * A[v][j]
                                     for v in range(graph.n))
            d_A = [[sum(d_U[v][i] * K[i][j]
                        for i in range(self.hidden_dim))
                    for j in range(self.hidden_dim)]
                   for v in range(graph.n)]
            d_from_A = _apply_S(weights, d_A, graph.n)
            d_H = [[d_H[v][j] - self.gamma * d_U[v][j] + d_from_A[v][j]
                    for j in range(self.hidden_dim)]
                   for v in range(graph.n)]

        # K = W - W^T, so dW = dK - dK^T.
        for i in range(self.hidden_dim):
            for j in range(self.hidden_dim):
                self.gW[i][j] = d_K[i][j] - d_K[j][i]

        # Encoder backward.
        for v in range(graph.n):
            dh = d_H[v]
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

        # SGD update.
        for j in range(self.hidden_dim):
            for k in range(self.in_dim):
                self.W1[j][k] -= self.lr * self.gW1[j][k]
            self.b1[j] -= self.lr * self.gb1[j]
            self.w_out[j] -= self.lr * self.gw_out[j]
        for i in range(self.hidden_dim):
            for j in range(self.hidden_dim):
                self.W[i][j] -= self.lr * self.gW[i][j]
        self.b_out -= self.lr * self.gb_out
        return loss

    # -- checkpointing ------------------------------------------------------

    def state_dict(self):
        return {
            "W1": copy.deepcopy(self.W1),
            "b1": copy.deepcopy(self.b1),
            "W": copy.deepcopy(self.W),
            "w_out": copy.deepcopy(self.w_out),
            "b_out": self.b_out,
        }

    def load_state_dict(self, state) -> None:
        self.W1 = copy.deepcopy(state["W1"])
        self.b1 = copy.deepcopy(state["b1"])
        self.W = copy.deepcopy(state["W"])
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
        self.zero_grad()
