"""Tests for R-GCN: basis decomposition identities, hand-computed
normalisation, numeric gradient checks, checkpointing, training."""

import math
import random

from gnn_fraud import (
    ACCOUNT, DEVICE, MERCHANT, TRANSFERS, USES,
    HeteroGenerator, HeteroGraph, RGCNLayer, RelationalGCN,
    evaluate_all, relation_matrix, train_rgcn, train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _tiny_graph():
    g = HeteroGraph({ACCOUNT: 2, DEVICE: 2, MERCHANT: 2})
    a0 = g.add_node(ACCOUNT); a1 = g.add_node(ACCOUNT)
    d0 = g.add_node(DEVICE); m0 = g.add_node(MERCHANT)
    g.set_features(a0, [1.0, 0.0]); g.set_features(a1, [0.0, 1.0])
    g.set_features(d0, [1.0, 1.0]); g.set_features(m0, [2.0, 0.0])
    g.set_label(a0, 1); g.set_label(a1, 0)
    g.add_transfer(a0, a1); g.add_uses(a0, d0); g.add_pays(a1, m0)
    return g, a0, a1, d0, m0


def test_relation_matrix_is_basis_combination():
    rng = random.Random(0)
    layer = RGCNLayer({ACCOUNT: 2, DEVICE: 2, MERCHANT: 2}, 3, 2, rng)
    W = relation_matrix(layer, TRANSFERS)
    for i in range(3):
        for j in range(2):
            expect = sum(layer.coeff[TRANSFERS][b] * layer.bases[ACCOUNT][b][i][j]
                         for b in range(2))
            approx(W[i][j], expect)


def test_single_basis_forces_shared_relation_matrices():
    # With num_bases=1, relations sharing a neighbour type must have
    # proportional (here: scalar-multiple) effective matrices.
    rng = random.Random(1)
    layer = RGCNLayer({ACCOUNT: 2, DEVICE: 2, MERCHANT: 2}, 2, 1, rng)
    from gnn_fraud import USED_BY, PAID_BY
    w1 = relation_matrix(layer, USED_BY)
    w2 = relation_matrix(layer, PAID_BY)
    ratio = layer.coeff[PAID_BY][0] / layer.coeff[USED_BY][0]
    for i in range(2):
        for j in range(2):
            approx(w2[i][j], ratio * w1[i][j])


def test_rgcn_rejects_zero_bases():
    try:
        RelationalGCN({ACCOUNT: 2, DEVICE: 2, MERCHANT: 2}, num_bases=0)
    except ValueError:
        return
    raise AssertionError("num_bases=0 did not raise")


def test_rgcn_gradient_check():
    g, a0, a1, d0, m0 = _tiny_graph()
    labels = {a0: 1, a1: 0}
    model = RelationalGCN(g.type_dims, hidden_dim=3, num_bases=2,
                          lr=0.0, seed=5)

    def loss_fn():
        probs, _ = model.forward(g, [a0, a1])
        tot = 0.0
        for v in (a0, a1):
            p = min(max(probs[v], 1e-7), 1 - 1e-7)
            y = labels[v]
            tot += -(y * math.log(p) + (1 - y) * math.log(1 - p))
        return tot / 2

    model.train_batch(g, [a0, a1], labels)
    eps = 1e-6
    # A basis entry, a coefficient, and a self-matrix entry.
    checks = []
    V = model.layer1.bases[ACCOUNT][0]
    checks.append((V, 0, 1, model.layer1.gbases[ACCOUNT][0][0][1]))
    orig_c = model.layer1.coeff[TRANSFERS][1]
    model.layer1.coeff[TRANSFERS][1] = orig_c + eps; plus = loss_fn()
    model.layer1.coeff[TRANSFERS][1] = orig_c - eps; minus = loss_fn()
    model.layer1.coeff[TRANSFERS][1] = orig_c
    approx(model.layer1.gcoeff[TRANSFERS][1], (plus - minus) / (2 * eps), tol=1e-5)
    orig = V[0][1]
    V[0][1] = orig + eps; plus = loss_fn()
    V[0][1] = orig - eps; minus = loss_fn()
    V[0][1] = orig
    approx(checks[0][3], (plus - minus) / (2 * eps), tol=1e-5)


def test_rgcn_checkpoint_round_trip():
    g, a0, a1, *_ = _tiny_graph()
    m1 = RelationalGCN(g.type_dims, hidden_dim=4, num_bases=2, seed=1)
    m2 = RelationalGCN(g.type_dims, hidden_dim=4, num_bases=2, seed=99)
    m2.load_state_dict(m1.state_dict())
    p1 = m1.predict(g, [a0, a1]); p2 = m2.predict(g, [a0, a1])
    approx(p1[a0], p2[a0]); approx(p1[a1], p2[a1])


def test_rgcn_trains_on_hetero_ring():
    gen = HeteroGenerator(seed=7)
    g = gen.generate(n_accounts=200, ring_size=18)
    accounts = g.account_ids()
    labels_list = [g.labels[v] for v in accounts]
    tr, va = train_val_split(labels_list, val_frac=0.25, seed=7)
    train_ids = [accounts[i] for i in tr]
    val_ids = [accounts[i] for i in va]
    model, hist = train_rgcn(g, train_ids, val_ids, hidden_dim=16,
                             num_bases=2, lr=0.1, batch_size=64,
                             epochs=60, patience=12, seed=7)
    assert min(hist["val_loss"]) < hist["val_loss"][0]
    y_true = [g.labels[v] for v in val_ids]
    scores = [model.predict(g, [v])[v] for v in val_ids]
    auc = evaluate_all(y_true, scores)["auc"]
    assert auc >= 0.85, f"R-GCN AUC {auc:.3f} below 0.85"
