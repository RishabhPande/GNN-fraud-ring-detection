"""Tests for GatedGCN: hand-computed layer forward (gate values,
closed-gate and constant-gate limits), isolated-node behaviour,
numeric gradient checks at the layer (including the input gradient)
and end to end (including w_gate and b_gate off their inits),
checkpointing, bad-parameter rejection, and training dynamics on
the dense ring."""

import math
import random

from gnn_fraud import (
    GatedLayer,
    Graph,
    GraphGatedGCN,
    GraphGenerator,
    edge_gate,
    evaluate_all,
    gate_weights,
    train_gated,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_gated_layer_hand_computed_gate():
    # w_gate reads only the source state: gate = sigmoid(h_u).
    rng = random.Random(0)
    layer = GatedLayer(1, 1, rng)
    layer.W_self = [[0.0]]
    layer.W_neigh = [[1.0]]
    layer.w_gate = [0.0, 1.0]
    layer.b_gate = 0.0
    layer.b = [0.0]
    g = Graph(2, 1)
    g.add_edge(0, 1)
    out, _ = layer.forward(g, [[0.0], [2.0]])
    # Node 0 takes sigmoid(2) * 2 from node 1 plus its residual 0;
    # node 1 takes sigmoid(0) * 0 = 0 from node 0 plus its residual 2.
    approx(out[0][0], 2.0 / (1.0 + math.exp(-2.0)))
    approx(out[1][0], 2.0)


def test_gated_closed_gates_kill_the_wiring():
    # A very negative gate bias closes every gate: the output is
    # the self transform alone, neighbours change nothing.
    rng = random.Random(0)
    layer = GatedLayer(1, 1, rng)
    layer.W_self = [[2.0]]
    layer.W_neigh = [[5.0]]
    layer.w_gate = [0.0, 0.0]
    layer.b_gate = -30.0
    layer.b = [1.0]
    g = Graph(2, 1)
    g.add_edge(0, 1)
    out, _ = layer.forward(g, [[3.0], [100.0]])
    # Self transform 2 * 3 + bias 1 + residual 3 = 10, gate shut.
    assert abs(out[0][0] - 10.0) < 1e-9


def test_gated_zero_gate_vector_is_constant_half_gates():
    rng = random.Random(0)
    layer = GatedLayer(1, 1, rng)
    layer.W_self = [[0.0]]
    layer.W_neigh = [[1.0]]
    layer.w_gate = [0.0, 0.0]
    layer.b_gate = 0.0
    layer.b = [0.0]
    g = Graph(2, 1)
    g.add_edge(0, 1)
    out, _ = layer.forward(g, [[4.0], [2.0]])
    # Half gates: node 0 gets 0.5 * 2 + residual 4; node 1 gets
    # 0.5 * 4 + residual 2.
    approx(out[0][0], 5.0)
    approx(out[1][0], 4.0)


def test_gated_isolated_node_uses_self_only():
    rng = random.Random(0)
    layer = GatedLayer(1, 1, rng)
    layer.W_self = [[2.0]]
    layer.W_neigh = [[5.0]]
    layer.b = [1.0]
    g = Graph(1, 1)
    out, _ = layer.forward(g, [[3.0]])
    # Self transform 2 * 3 + bias 1 + residual 3, no neighbours.
    approx(out[0][0], 10.0)
    assert gate_weights(layer, g, [[3.0]], 0) == {}


def test_gated_edge_gate_matches_sigmoid():
    rng = random.Random(0)
    layer = GatedLayer(2, 2, rng)
    layer.w_gate = [0.3, -0.7, 0.5, 0.2]
    layer.b_gate = 0.4
    s = 0.4 + 0.3 * 0.5 - 0.7 * -1.0 + 0.5 * 1.5 + 0.2 * 0.25
    approx(edge_gate(layer, [0.5, -1.0], [1.5, 0.25]),
           1.0 / (1.0 + math.exp(-s)))


def test_gated_bad_params_rejected():
    try:
        GraphGatedGCN(6, hidden_dim=0)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_gated_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = GraphGatedGCN(2, hidden_dim=3, lr=0.0, seed=5)
    model.layer1.w_gate = [x + 0.3 for x in model.layer1.w_gate]
    model.layer1.b_gate = 0.2
    model.layer2.w_gate = [x - 0.2 for x in model.layer2.w_gate]
    model.layer2.b_gate = -0.1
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

    for layer in (model.layer1, model.layer2):
        for attr, gattr in (("W_self", "gW_self"), ("W_neigh", "gW_neigh")):
            W = getattr(layer, attr)
            G = getattr(layer, gattr)
            for i in range(len(W)):
                for j in range(len(W[i])):
                    check(G[i][j],
                          lambda W=W, i=i, j=j: W[i][j],
                          lambda v, W=W, i=i, j=j: W[i].__setitem__(j, v))
        for j in range(len(layer.w_gate)):
            check(layer.gw_gate[j],
                  lambda layer=layer, j=j: layer.w_gate[j],
                  lambda v, layer=layer, j=j: layer.w_gate.__setitem__(j, v))
        check(layer.gb_gate,
              lambda layer=layer: layer.b_gate,
              lambda v, layer=layer: setattr(layer, "b_gate", v))
        for i in range(layer.out_dim):
            check(layer.gb[i],
                  lambda layer=layer, i=i: layer.b[i],
                  lambda v, layer=layer, i=i: layer.b.__setitem__(i, v))
    for i in range(model.hidden_dim):
        check(model.gw_out[i],
              lambda i=i: model.w_out[i],
              lambda v, i=i: model.w_out.__setitem__(i, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_gated_layer_input_gradient_check():
    rng = random.Random(3)
    layer = GatedLayer(2, 2, rng)
    layer.w_gate = [0.3, -0.7, 0.5, 0.2]
    layer.b_gate = 0.4
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    H = [[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]]
    out, cache = layer.forward(g, H)
    d_out = [[1.0, -0.5], [0.25, 2.0], [-1.0, 0.75]]
    d_H = layer.backward(d_out, cache)
    eps = 1e-6

    def scalar():
        o, _ = layer.forward(g, H)
        return sum(o[v][j] * d_out[v][j]
                   for v in range(3) for j in range(2))

    for v in range(3):
        for j in range(2):
            orig = H[v][j]
            H[v][j] = orig + eps
            plus = scalar()
            H[v][j] = orig - eps
            minus = scalar()
            H[v][j] = orig
            approx(d_H[v][j], (plus - minus) / (2 * eps), tol=1e-5)


def test_gated_checkpoint_round_trip():
    model = GraphGatedGCN(6, hidden_dim=8, seed=1)
    state = model.state_dict()
    model2 = GraphGatedGCN(6, hidden_dim=8, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict(g, [0, 1])
    p2 = model2.predict(g, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


def test_gated_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_gated(g, train_ids, val_ids, hidden_dim=16,
                           lr=0.1, batch_size=64, epochs=60,
                           patience=12, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.90
