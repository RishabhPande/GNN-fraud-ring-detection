"""Tests for NGCF: hand-computed interaction messages, the
W2 = 0 degradation to an additive GCN-style layer, the
isolated-node self message, numeric gradient checks end to end
(including both interaction matrices), checkpointing,
bad-parameter rejection, and training dynamics on the dense
ring."""

import math
import random

from gnn_fraud import (
    Graph,
    GraphGenerator,
    GraphNGCF,
    NGCFLayer,
    evaluate_all,
    train_ngcf,
    train_val_split,
)
from gnn_fraud.ngcf import _norm_weights_self_loop


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _two_node_graph():
    g = Graph(2, 1)
    g.add_edge(0, 1)
    g.set_features(0, [1.0])
    g.set_features(1, [3.0])
    return g


def _layer(dim=1, W1=None, W2=None, b=None):
    layer = NGCFLayer(dim, random.Random(0))
    if W1 is not None:
        layer.W1 = [list(row) for row in W1]
    if W2 is not None:
        layer.W2 = [list(row) for row in W2]
    if b is not None:
        layer.b = list(b)
    layer.zero_grad()
    return layer


# ---------------------------------------------------------------------------
# hand-computed messages
# ---------------------------------------------------------------------------


def test_ngcf_layer_two_node_hand_computed():
    g = _two_node_graph()
    weights = _norm_weights_self_loop(g)
    # Every weight is 1 / sqrt(2 * 2) = 0.5 (self-loops included).
    # W1 = [[1]], W2 = [[2]], H = [[1], [3]]:
    # pre_0 = 0.5 (1*1 + 2*1*1) + 0.5 (1*3 + 2*1*3) = 1.5 + 4.5 = 6
    # pre_1 = 0.5 (1*3 + 2*3*3) + 0.5 (1*1 + 2*3*1) = 10.5 + 3.5 = 14
    layer = _layer(W1=[[1.0]], W2=[[2.0]], b=[0.0])
    out, _ = layer.forward(weights, [[1.0], [3.0]])
    approx(out[0][0], 6.0)
    approx(out[1][0], 14.0)


def test_ngcf_interaction_is_pairwise_not_additive():
    # Same neighbour state, different target state: the additive
    # term cannot tell the two targets apart, the interaction
    # term can. With W1 = 0 and W2 = [[1]] a node's message from
    # a neighbour with state 2 is 0.5 * h_v * 2 = h_v (plus its
    # self message 0.5 * h_v * h_v).
    g = _two_node_graph()
    weights = _norm_weights_self_loop(g)
    layer = _layer(W1=[[0.0]], W2=[[1.0]], b=[0.0])
    out, _ = layer.forward(weights, [[1.0], [2.0]])
    # pre_0 = 0.5 * 1 * 1 (self) + 0.5 * 1 * 2 (neighbour) = 1.5
    # pre_1 = 0.5 * 2 * 2 (self) + 0.5 * 2 * 1 (neighbour) = 3.0
    approx(out[0][0], 1.5)
    approx(out[1][0], 3.0)


def test_ngcf_zero_interaction_degrades_to_additive():
    # W2 = 0: pre_v is the plain self-looped normalised sum of
    # W1 @ h_u, the GCN layer's update. Two-node graph, W1 = [[1]]:
    # pre_0 = pre_1 = 0.5 * 1 + 0.5 * 3 = 2.
    g = _two_node_graph()
    weights = _norm_weights_self_loop(g)
    layer = _layer(W1=[[1.0]], W2=[[0.0]], b=[0.0])
    out, _ = layer.forward(weights, [[1.0], [3.0]])
    approx(out[0][0], 2.0)
    approx(out[1][0], 2.0)


def test_ngcf_isolated_node_gets_self_message_only():
    g = Graph(3, 1)
    g.add_edge(0, 1)
    weights = _norm_weights_self_loop(g)
    # Node 2 is isolated: its only weight is the self-loop at
    # 1 / (0 + 1) = 1, so pre = W1 h + W2 (h * h) + b exactly.
    layer = _layer(W1=[[2.0]], W2=[[3.0]], b=[0.5])
    out, _ = layer.forward(weights, [[1.0], [3.0], [2.0]])
    approx(out[2][0], 2.0 * 2.0 + 3.0 * 4.0 + 0.5)


def test_ngcf_bad_params_rejected():
    for kwargs in ({"hidden_dim": 0},):
        try:
            GraphNGCF(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    try:
        NGCFLayer(0, random.Random(0))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for dim=0")


# ---------------------------------------------------------------------------
# numeric gradient check
# ---------------------------------------------------------------------------


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_ngcf_model_gradient_check():
    # Perturb every parameter - encoder, both layers' W1, W2 and
    # bias, and the head - and compare with the gradients
    # train_batch accumulates at lr=0.0. The W2 checks are the
    # ones that matter: the interaction gradient must reach the
    # neighbour scaled by the target's state AND the target
    # scaled by the neighbour's state; dropping either half
    # fails them.
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = GraphNGCF(2, hidden_dim=3, lr=0.0, seed=5)
    model.train_batch(g, [0, 1, 2, 3], labels)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps)
        plus = _loss(model, g, labels)
        set_(orig - eps)
        minus = _loss(model, g, labels)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-5)

    def check_matrix(mat, gmat):
        for i in range(len(mat)):
            for j in range(len(mat[i])):
                check(gmat[i][j],
                      lambda i=i, j=j: mat[i][j],
                      lambda v, i=i, j=j: mat[i].__setitem__(j, v))

    check_matrix(model.W_enc, model.gW_enc)
    for i in range(model.hidden_dim):
        check(model.gb_enc[i],
              lambda i=i: model.b_enc[i],
              lambda v, i=i: model.b_enc.__setitem__(i, v))
    for layer in model.layers:
        check_matrix(layer.W1, layer.gW1)
        check_matrix(layer.W2, layer.gW2)
        for i in range(layer.dim):
            check(layer.gb[i],
                  lambda i=i, layer=layer: layer.b[i],
                  lambda v, i=i, layer=layer: layer.b.__setitem__(i, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def test_ngcf_checkpoint_round_trip():
    model = GraphNGCF(6, hidden_dim=8, seed=1)
    state = model.state_dict()
    model2 = GraphNGCF(6, hidden_dim=8, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict(g, [0, 1])
    p2 = model2.predict(g, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


# ---------------------------------------------------------------------------
# training dynamics
# ---------------------------------------------------------------------------


def test_ngcf_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_ngcf(g, train_ids, val_ids, hidden_dim=16,
                          lr=0.5, batch_size=64, epochs=100,
                          patience=25, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.85


def test_ngcf_interaction_weights_move_in_training():
    # The mechanism claim is that W2 trains, not that it sits at
    # its init: after training on the dense ring at least one
    # layer's interaction matrix must be well off its start.
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    fresh = GraphNGCF(g.feature_dim, hidden_dim=16, seed=7)
    model, _ = train_ngcf(g, train_ids, val_ids, hidden_dim=16,
                          lr=0.5, batch_size=64, epochs=100,
                          patience=25, seed=7)
    moved = 0.0
    for layer, fresh_layer in zip(model.layers, fresh.layers):
        for row, fresh_row in zip(layer.W2, fresh_layer.W2):
            for a, b in zip(row, fresh_row):
                moved = max(moved, abs(a - b))
    assert moved > 0.01
