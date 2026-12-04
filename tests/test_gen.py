"""Tests for GENConv: hand-computed softmax aggregation (the
beta = 0 mean identity, the large-beta max limit, the negative
anti-max limit), the isolated-node zero aggregation, numeric
gradient checks at the layer (including beta and the input
gradient) and end to end, checkpointing, bad-parameter
rejection, and training dynamics on the dense ring."""

import math

from gnn_fraud import (
    GENLayer,
    Graph,
    GraphGEN,
    GraphGenerator,
    evaluate_all,
    softmax_aggregation,
    softmax_weights,
    train_gen,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _star_graph():
    # Node 0 wired to 1 and 2; nodes 1 and 2 wired only to 0.
    g = Graph(3, 1)
    g.add_edge(0, 1)
    g.add_edge(0, 2)
    return g


# ---------------------------------------------------------------------------
# hand-computed aggregation
# ---------------------------------------------------------------------------


def test_gen_aggregation_beta_zero_is_mean():
    g = _star_graph()
    H = [[0.0], [1.0], [3.0]]
    agg = softmax_aggregation(g, H, 0.0)
    approx(agg[0][0], 2.0)   # mean of 1 and 3
    approx(agg[1][0], 0.0)   # only neighbor is node 0, value 0
    approx(agg[2][0], 0.0)


def test_gen_aggregation_large_beta_is_max():
    g = _star_graph()
    H = [[0.0], [1.0], [3.0]]
    agg = softmax_aggregation(g, H, 50.0)
    approx(agg[0][0], 3.0, tol=1e-6)


def test_gen_aggregation_negative_beta_is_min():
    g = _star_graph()
    H = [[0.0], [1.0], [3.0]]
    agg = softmax_aggregation(g, H, -50.0)
    approx(agg[0][0], 1.0, tol=1e-6)


def test_gen_aggregation_hand_computed_weights():
    # beta = ln 2 on values 0 and 1: weights proportional to
    # 1 and 2, so the aggregate is 2/3.
    g = Graph(3, 1)
    g.add_edge(0, 1)
    g.add_edge(0, 2)
    H = [[9.0], [0.0], [1.0]]
    agg = softmax_aggregation(g, H, math.log(2.0))
    approx(agg[0][0], 2.0 / 3.0)
    neigh, weights = softmax_weights(g, H, math.log(2.0), 0)
    assert neigh == [1, 2]
    approx(weights[0][0], 1.0 / 3.0)
    approx(weights[1][0], 2.0 / 3.0)
    approx(sum(w[0] for w in weights), 1.0)


def test_gen_aggregation_isolated_node_is_zero():
    g = Graph(3, 1)
    g.add_edge(0, 1)
    agg = softmax_aggregation(g, [[1.0], [3.0], [7.0]], 2.0)
    approx(agg[2][0], 0.0)


def test_gen_aggregation_per_dimension_independence():
    # Dimension 0's max neighbor is node 1, dimension 1's is
    # node 2: a large beta must pick each dimension's own max,
    # which a scalar-per-neighbor attention cannot express.
    g = _star_graph()
    H = [[0.0, 0.0], [5.0, 1.0], [2.0, 4.0]]
    agg = softmax_aggregation(g, H, 50.0)
    approx(agg[0][0], 5.0, tol=1e-6)
    approx(agg[0][1], 4.0, tol=1e-6)


def test_gen_bad_params_rejected():
    for kwargs in ({"in_dim": 0}, {"out_dim": 0}):
        try:
            GENLayer(**{"in_dim": 2, "out_dim": 2, **kwargs})
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    try:
        GraphGEN(6, hidden_dim=0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for hidden_dim=0")
    try:
        softmax_aggregation(_star_graph(), [[1.0]], 1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for wrong row count")


# ---------------------------------------------------------------------------
# numeric gradient checks
# ---------------------------------------------------------------------------


def _layer_loss(layer, g, H, readout):
    out, _ = layer.forward(g, H)
    return sum(readout[v][j] * out[v][j]
               for v in range(g.n) for j in range(layer.out_dim))


def test_gen_layer_gradient_check():
    # Perturb every layer parameter (both matrices, the bias,
    # and beta set off a round value) plus every input coordinate,
    # and compare with the analytic gradients. The beta check is
    # the one that matters: its gradient is the weighted variance
    # term, and dropping it or the (h - agg) factor fails here.
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.add_edge(0, 2)
    H = [[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0], [0.1, 0.4]]
    readout = [[0.3, -0.7], [1.1, 0.2], [-0.4, 0.9], [0.6, -1.3]]
    layer = GENLayer(2, 2, beta=0.7, lr=0.0, seed=5)
    _, cache = layer.forward(g, H)
    d_H = layer.backward(g, cache, readout)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps)
        plus = _layer_loss(layer, g, H, readout)
        set_(orig - eps)
        minus = _layer_loss(layer, g, H, readout)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-5)

    for name in ("W_self", "W_agg"):
        mat = getattr(layer, name)
        grad = getattr(layer, "g" + name)
        for i in range(len(mat)):
            for j in range(len(mat[i])):
                check(grad[i][j],
                      lambda i=i, j=j, mat=mat: mat[i][j],
                      lambda v, i=i, j=j, mat=mat: mat[i].__setitem__(j, v))
    for i in range(layer.out_dim):
        check(layer.gb[i],
              lambda i=i: layer.b[i],
              lambda v, i=i: layer.b.__setitem__(i, v))
    check(layer.gbeta, lambda: layer.beta,
          lambda v: setattr(layer, "beta", v))
    for v in range(g.n):
        for j in range(2):
            check(d_H[v][j],
                  lambda v=v, j=j: H[v][j],
                  lambda val, v=v, j=j: H[v].__setitem__(j, val))


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_gen_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.add_edge(0, 2)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = GraphGEN(2, hidden_dim=3, beta_init=0.7, lr=0.0, seed=5)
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
        for name in ("W_self", "W_agg"):
            mat = getattr(layer, name)
            grad = getattr(layer, "g" + name)
            for i in range(len(mat)):
                for j in range(len(mat[i])):
                    check(grad[i][j],
                          lambda i=i, j=j, mat=mat: mat[i][j],
                          lambda v, i=i, j=j, mat=mat: mat[i].__setitem__(j, v))
        for i in range(layer.out_dim):
            check(layer.gb[i],
                  lambda i=i, layer=layer: layer.b[i],
                  lambda v, i=i, layer=layer: layer.b.__setitem__(i, v))
        check(layer.gbeta,
              lambda layer=layer: layer.beta,
              lambda v, layer=layer: setattr(layer, "beta", v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def test_gen_checkpoint_round_trip():
    model = GraphGEN(6, hidden_dim=8, seed=1)
    state = model.state_dict()
    model2 = GraphGEN(6, hidden_dim=8, seed=99)
    model2.load_state_dict(state)
    assert model2.betas() == model.betas()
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


def test_gen_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_gen(g, train_ids, val_ids, hidden_dim=16,
                         lr=0.1, batch_size=64, epochs=60,
                         patience=12, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.90


def test_gen_beta_moves_off_init_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_gen(g, train_ids, val_ids, hidden_dim=16,
                         beta_init=1.0, lr=0.1, batch_size=64,
                         epochs=60, patience=12, seed=7)
    b1, b2 = model.betas()
    assert abs(b1 - 1.0) > 1e-3 or abs(b2 - 1.0) > 1e-3
