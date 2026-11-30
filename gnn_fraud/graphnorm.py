"""GraphNorm GCN (Cai et al., 2021), from scratch.

PairNorm in this repo normalizes the whole embedding cloud at
once: one mean, one Frobenius norm, one invariant for every
dimension together. GraphNorm normalizes per dimension instead,
and it makes the centering itself learnable::

    mu_j    = mean_v H_vj
    c_vj    = H_vj - alpha_j * mu_j
    sigma_j = sqrt(mean_v c_vj^2 + eps)
    Y_vj    = gamma_j * c_vj / sigma_j + beta_j

``alpha_j`` is a learnable coefficient per dimension: at
``alpha = 1`` the dimension is fully centered (its mean is
removed), at ``alpha = 0`` it is not centered at all, and
training chooses how much of the graph mean each dimension
should keep. That choice is the paper's point: the graph mean
carries information on some graphs (a fraud ring shifting the
whole neighborhood's average behavior is exactly such a case),
so removing it unconditionally, the way a plain per-dimension
normalization would, throws signal away. ``gamma`` and
``beta`` are the usual learnable scale and shift per dimension.

Two properties follow directly and the tests pin both:

* with ``alpha = 1, gamma = 1, beta = 0`` every output column
  has mean exactly 0 and mean square exactly 1 (up to ``eps``),
  and
* with ``alpha = 0`` the output column's mean is
  ``gamma_j * mu_j / sigma_j + beta_j``: the mean survives,
  rescaled, instead of being removed.

Backprop runs per dimension. With ``chat = c / sigma`` and
``dY`` the output gradient, the normalization Jacobian gives
``dC = (gamma / sigma) * (dY - chat * mean_v(dY_v * chat_v))``
(the radial term, as in PairNorm, but per column), the
centering transpose is centering again, so
``dH = dC - alpha * mean_v(dC_v)`` broadcast over rows, and
``d alpha_j = -mu_j * sum_v dC_vj``,
``d gamma_j = sum_v dY_vj * chat_vj``, ``d beta_j = sum_v dY_vj``.

The model is a stack of :class:`~gnn_fraud.gcn.GCNLayer`s with
a GraphNorm after each one, ``n_layers=2`` by default, then the
usual linear + sigmoid head. All linear algebra is hand-rolled
lists-of-floats - no numpy, no torch.
"""

from __future__ import annotations

import copy
import math
import random

from gnn_fraud.gcn import GCNLayer

EPS = 1e-5


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _bce(p: float, y: int) -> float:
    p = min(max(p, 1e-7), 1.0 - 1e-7)
    return -(y * math.log(p) + (1 - y) * math.log(1.0 - p))


class GraphNorm:
    """One GraphNorm map with learnable per-dimension
    ``alpha`` (mean-shift coefficient), ``gamma`` and ``beta``.

    ``alpha`` starts at 1.0 (full centering), ``gamma`` at 1.0
    and ``beta`` at 0.0, so an untrained GraphNorm is exactly a
    per-dimension standardization.
    """

    def __init__(self, width: int):
        if width <= 0:
            raise ValueError("width must be positive")
        self.width = width
        self.alpha = [1.0] * width
        self.gamma = [1.0] * width
        self.beta = [0.0] * width
        self.zero_grad()

    def zero_grad(self) -> None:
        self.galpha = [0.0] * self.width
        self.ggamma = [0.0] * self.width
        self.gbeta = [0.0] * self.width

    def forward(self, H: list[list[float]]):
        """Returns (Y, cache)."""
        n = len(H)
        if n == 0:
            raise ValueError("H must have at least one row")
        if any(len(row) != self.width for row in H):
            raise ValueError("all rows of H must match the norm width")
        mu = [sum(H[v][j] for v in range(n)) / n
              for j in range(self.width)]
        centered = [[H[v][j] - self.alpha[j] * mu[j]
                     for j in range(self.width)] for v in range(n)]
        sigma = []
        for j in range(self.width):
            var = sum(centered[v][j] ** 2 for v in range(n)) / n
            sigma.append(math.sqrt(var + EPS))
        Y = [[self.gamma[j] * centered[v][j] / sigma[j] + self.beta[j]
              for j in range(self.width)] for v in range(n)]
        cache = {"mu": mu, "centered": centered, "sigma": sigma}
        return Y, cache

    def backward(self, dY: list[list[float]], cache) -> list[list[float]]:
        """Gradient w.r.t. the input; accumulates gradients for
        alpha, gamma and beta. See the module docstring."""
        mu, centered, sigma = cache["mu"], cache["centered"], cache["sigma"]
        n = len(dY)
        dC = [[0.0] * self.width for _ in range(n)]
        for j in range(self.width):
            chat = [centered[v][j] / sigma[j] for v in range(n)]
            radial = sum(dY[v][j] * chat[v] for v in range(n)) / n
            for v in range(n):
                dC[v][j] = (self.gamma[j] / sigma[j]) * (
                    dY[v][j] - chat[v] * radial)
                self.ggamma[j] += dY[v][j] * chat[v]
                self.gbeta[j] += dY[v][j]
            self.galpha[j] += -mu[j] * sum(dC[v][j] for v in range(n))
        dH = [[0.0] * self.width for _ in range(n)]
        for j in range(self.width):
            mean_dc = sum(dC[v][j] for v in range(n)) / n
            for v in range(n):
                dH[v][j] = dC[v][j] - self.alpha[j] * mean_dc
        return dH

    def step(self, lr: float) -> None:
        for j in range(self.width):
            self.alpha[j] -= lr * self.galpha[j]
            self.gamma[j] -= lr * self.ggamma[j]
            self.beta[j] -= lr * self.gbeta[j]

    def state_dict(self):
        return {"alpha": copy.deepcopy(self.alpha),
                "gamma": copy.deepcopy(self.gamma),
                "beta": copy.deepcopy(self.beta)}

    def load_state_dict(self, state) -> None:
        self.alpha = copy.deepcopy(state["alpha"])
        self.gamma = copy.deepcopy(state["gamma"])
        self.beta = copy.deepcopy(state["beta"])
        self.zero_grad()


def graphnorm(H: list[list[float]], alpha=None, gamma=None, beta=None):
    """The GraphNorm map alone (no cache), with the given
    per-dimension parameters (defaults: alpha 1, gamma 1,
    beta 0 - plain standardization)."""
    width = len(H[0]) if H else 0
    norm = GraphNorm(width)
    if alpha is not None:
        norm.alpha = list(alpha)
    if gamma is not None:
        norm.gamma = list(gamma)
    if beta is not None:
        norm.beta = list(beta)
    Y, _ = norm.forward(H)
    return Y


class GraphNormGCN:
    """A stack of GCN layers, each followed by GraphNorm, with a
    linear + sigmoid head. ``predict`` returns
    ``{v: probability}`` like the other models."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 16,
        n_layers: int = 2,
        lr: float = 0.5,
        seed: int = 0,
    ):
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if n_layers <= 0:
            raise ValueError("n_layers must be positive")
        self.rng = random.Random(seed)
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lr = lr
        self.layers: list[GCNLayer] = []
        self.norms: list[GraphNorm] = []
        dim = in_dim
        for _ in range(n_layers):
            self.layers.append(GCNLayer(dim, hidden_dim, self.rng))
            self.norms.append(GraphNorm(hidden_dim))
            dim = hidden_dim
        out_scale = math.sqrt(2.0 / (hidden_dim + 1))
        self.w_out = [self.rng.uniform(-out_scale, out_scale)
                      for _ in range(hidden_dim)]
        self.b_out = 0.0
        self.gw_out = [0.0] * hidden_dim
        self.gb_out = 0.0

    def forward(self, graph, targets: list[int]):
        H = [list(row) for row in graph.features]
        layer_caches, norm_caches = [], []
        for layer, norm in zip(self.layers, self.norms):
            H, lc = layer.forward(graph, H)
            H, nc = norm.forward(H)
            layer_caches.append(lc)
            norm_caches.append(nc)
        probs: dict[int, float] = {}
        for v in targets:
            z = sum(w * h for w, h in zip(self.w_out, H[v])) + self.b_out
            probs[v] = _sigmoid(z)
        cache = {"layer_caches": layer_caches, "norm_caches": norm_caches,
                 "H": H, "targets": list(targets)}
        return probs, cache

    def embeddings(self, graph) -> list[list[float]]:
        H = [list(row) for row in graph.features]
        for layer, norm in zip(self.layers, self.norms):
            H, _ = layer.forward(graph, H)
            H, _ = norm.forward(H)
        return H

    def predict(self, graph, targets: list[int]) -> dict[int, float]:
        probs, _ = self.forward(graph, targets)
        return probs

    def train_batch(self, graph, targets: list[int], labels: dict[int, int],
                    pos_weight: float = 1.0) -> float:
        """One full-batch SGD step scored on ``targets``. Returns
        mean weighted BCE loss. ``lr=0.0`` accumulates gradients
        without moving the weights, which the numeric gradient
        check relies on. Gradients for the norm parameters are
        exposed as ``model.norms[i].galpha`` etc. and, for the
        gradient check, the layer and head gradients are on the
        layers and the model as in the other GCN-family models."""
        for layer in self.layers:
            layer.zero_grad()
        for norm in self.norms:
            norm.zero_grad()
        self.gw_out = [0.0] * self.hidden_dim
        self.gb_out = 0.0

        probs, cache = self.forward(graph, targets)
        H = cache["H"]
        B = len(targets)
        wts = {v: (pos_weight if labels[v] == 1 else 1.0)
               for v in targets}
        loss = sum(wts[v] * _bce(probs[v], labels[v])
                   for v in targets) / B

        dH = [[0.0] * self.hidden_dim for _ in range(graph.n)]
        for v in targets:
            dl = wts[v] * (probs[v] - labels[v]) / B
            if dl == 0.0:
                continue
            for j in range(self.hidden_dim):
                self.gw_out[j] += dl * H[v][j]
                dH[v][j] = dl * self.w_out[j]
            self.gb_out += dl

        for li in reversed(range(self.n_layers)):
            dH = self.norms[li].backward(dH, cache["norm_caches"][li])
            dH = self.layers[li].backward(dH, cache["layer_caches"][li])

        for layer, norm in zip(self.layers, self.norms):
            layer.step(self.lr)
            norm.step(self.lr)
        for j in range(self.hidden_dim):
            self.w_out[j] -= self.lr * self.gw_out[j]
        self.b_out -= self.lr * self.gb_out
        return loss

    def state_dict(self):
        return {
            "layers": [layer.state_dict() for layer in self.layers],
            "norms": [norm.state_dict() for norm in self.norms],
            "w_out": copy.deepcopy(self.w_out),
            "b_out": self.b_out,
        }

    def load_state_dict(self, state) -> None:
        if len(state["layers"]) != self.n_layers:
            raise ValueError("checkpoint layer count does not match")
        for layer, saved in zip(self.layers, state["layers"]):
            layer.load_state_dict(saved)
        for norm, saved in zip(self.norms, state["norms"]):
            norm.load_state_dict(saved)
        self.w_out = copy.deepcopy(state["w_out"])
        self.b_out = state["b_out"]
