"""Tests for MoNet / GMMConv: hand-computed pseudo-coordinates
and Gaussian weights, the far-kernel and wide-kernel limiting
cases, numeric gradient checks (including mu and log_sigma),
checkpointing, bad-parameter rejection, and training dynamics
on the dense ring."""

import math

from gnn_fraud import (
    GMMConvLayer,
    Graph,
    GraphGenerator,
    GraphGMM,
    evaluate_all,
    gaussian_kernel_weights,
    pseudo_coordinate,
    train_gmm,
    train_val_split,
)
import random


def approx(a, b, tol=1e-6):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_pseudo_coordinate_hand_computed():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    # deg(1) = 2, deg(0) = 1, deg(3) = 0.
    p = pseudo_coordinate(g, 1, 0)
    approx(p[0], 1.0 / math.sqrt(3.0))
    approx(p[1], 1.0 / math.sqrt(2.0))
    approx(pseudo_coordinate(g, 3, 3)[0], 1.0)
    approx(pseudo_coordinate(g, 3, 3)[1], 1.0)


def test_gaussian_kernel_weights_hand_computed():
    # p exactly at the centre: weight 1. One sigma away in one
    # dimension: exp(-0.5).
    mu = [[0.5, 0.5]]
    log_sigma = [[math.log(0.25), math.log(0.25)]]
    approx(gaussian_kernel_weights([0.5, 0.5], mu, log_sigma)[0], 1.0)
    approx(gaussian_kernel_weights([0.75, 0.5], mu, log_sigma)[0],
           math.exp(-0.5))


def test_gaussian_kernel_far_centre_is_silent():
    mu = [[-5.0, -5.0]]
    log_sigma = [[math.log(0.1), math.log(0.1)]]
    w = gaussian_kernel_weights([0.5, 0.5], mu, log_sigma)[0]
    assert w < 1e-12


def test_gmm_wide_kernel_tends_to_mean():
    # One kernel, huge width: every weight ~1, so the kernel
    # aggregation is the plain mean over self + neighbours.
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    for v, feats in enumerate([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]]):
        g.set_features(v, feats)
    layer = GMMConvLayer(2, 2, random.Random(0), n_kernels=1)
    layer.log_sigma = [[math.log(1e6), math.log(1e6)]]
    _, cache = layer.forward(g, g.features)
    aggs = cache[1]
    # Node 1 sources are [1, 0, 2]: mean of the three features.
    approx(aggs[1][0][0], (0.0 + 1.0 + 3.0) / 3.0, tol=1e-4)
    approx(aggs[1][0][1], (2.0 + 0.0 + 0.0) / 3.0, tol=1e-4)


def test_gmm_bad_params_rejected():
    for kwargs in ({"hidden_dim": 0}, {"n_kernels": 0}):
        try:
            GraphGMM(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    try:
        GMMConvLayer(0, 4, random.Random(0))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for in_dim=0")


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_gmm_model_gradient_check():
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
    model = GraphGMM(2, hidden_dim=3, n_kernels=3, lr=0.0, seed=5)
    # Move the kernel parameters off their inits so mu and
    # log_sigma gradients are exercised away from any symmetry.
    for layer in (model.layer1, model.layer2):
        for k in range(layer.n_kernels):
            layer.mu[k] = [m + 0.17 * (k + 1) for m in layer.mu[k]]
            layer.log_sigma[k] = [s + 0.11 * (k + 1)
                                  for s in layer.log_sigma[k]]
    model.train_batch(g, [0, 1, 2, 3], labels)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps)
        plus = _loss(model, g, labels)
        set_(orig - eps)
        minus = _loss(model, g, labels)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-4)

    for layer in (model.layer1, model.layer2):
        for i in range(len(layer.W_self)):
            for j in range(len(layer.W_self[i])):
                check(layer.gW_self[i][j],
                      lambda layer=layer, i=i, j=j: layer.W_self[i][j],
                      lambda v, layer=layer, i=i, j=j:
                      layer.W_self[i].__setitem__(j, v))
                for k in range(layer.n_kernels):
                    check(layer.gW_kernels[k][i][j],
                          lambda layer=layer, k=k, i=i, j=j:
                          layer.W_kernels[k][i][j],
                          lambda v, layer=layer, k=k, i=i, j=j:
                          layer.W_kernels[k][i].__setitem__(j, v))
        for k in range(layer.n_kernels):
            for d in range(layer.pseudo_dim):
                check(layer.gmu[k][d],
                      lambda layer=layer, k=k, d=d: layer.mu[k][d],
                      lambda v, layer=layer, k=k, d=d:
                      layer.mu[k].__setitem__(d, v))
                check(layer.glog_sigma[k][d],
                      lambda layer=layer, k=k, d=d: layer.log_sigma[k][d],
                      lambda v, layer=layer, k=k, d=d:
                      layer.log_sigma[k].__setitem__(d, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_gmm_checkpoint_round_trip():
    model = GraphGMM(6, hidden_dim=8, n_kernels=4, seed=1)
    state = model.state_dict()
    model2 = GraphGMM(6, hidden_dim=8, n_kernels=4, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict(g, [0, 1])
    p2 = model2.predict(g, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


def test_gmm_kernel_weights_rows_sum_bounded():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=50, ring_size=8)
    model = GraphGMM(6, hidden_dim=8, n_kernels=4, seed=0)
    rows = model.kernel_weights(g, 0)
    assert len(rows) == g.degree(0) + 1
    for row in rows:
        assert len(row) == 4
        assert all(0.0 < w <= 1.0 for w in row)


def test_gmm_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_gmm(g, train_ids, val_ids, hidden_dim=16,
                         lr=0.5, batch_size=64, epochs=100,
                         patience=25, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.90


def test_gmm_kernels_move_off_init():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_gmm(g, train_ids, val_ids, hidden_dim=16,
                         lr=0.5, batch_size=64, epochs=100,
                         patience=25, seed=7)
    fresh = GraphGMM(6, hidden_dim=16, n_kernels=4, seed=7)
    moved = any(abs(a - b) > 1e-3
                for layer, fresh_layer in (
                    (model.layer1, fresh.layer1),
                    (model.layer2, fresh.layer2))
                for row, fresh_row in zip(layer.mu, fresh_layer.mu)
                for a, b in zip(row, fresh_row))
    assert moved
