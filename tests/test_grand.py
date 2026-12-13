"""Tests for GRAND: hand-computed DropNode (zeroing plus the
inverted scaling, the rate-0 exact copy), mask sampling
(reproducible stream, rate extremes, bad rates), the
drop_rate = 0 identity with the deterministic averaged
propagation, a fresh mask per training batch, numeric gradient
checks end to end in the deterministic mode, checkpointing,
bad-parameter rejection, and training dynamics on the dense
ring, including scoring with profiles deleted."""

import math
import random

from gnn_fraud import (
    Graph,
    GraphGenerator,
    GraphGRAND,
    dropnode,
    evaluate_all,
    sample_node_keep_mask,
    train_grand,
    train_val_split,
)
from gnn_fraud.s2gc import averaged_propagation


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_dropnode_hand_computed():
    feats = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
    out = dropnode(feats, [True, False, True], 0.5)
    # Kept rows double (1 / (1 - 0.5)); the dropped row zeroes.
    assert out[0] == [2.0, 4.0]
    assert out[1] == [0.0, 0.0]
    assert out[2] == [10.0, 12.0]
    # The input is not mutated.
    assert feats[0] == [1.0, 2.0]


def test_dropnode_rate_zero_is_exact_copy():
    feats = [[0.5, -1.5], [2.0, 0.25]]
    out = dropnode(feats, [True, True], 0.0)
    assert out == feats
    assert out is not feats


def test_dropnode_bad_inputs_rejected():
    for fn in (
        lambda: dropnode([[1.0]], [True], 1.0),
        lambda: dropnode([[1.0]], [True], -0.1),
        lambda: dropnode([[1.0]], [True, False], 0.5),
        lambda: sample_node_keep_mask(3, 1.0, random.Random(0)),
        lambda: sample_node_keep_mask(-1, 0.5, random.Random(0)),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_sample_node_keep_mask_reproducible_and_rate_zero_keeps_all():
    m1 = sample_node_keep_mask(50, 0.5, random.Random(3))
    m2 = sample_node_keep_mask(50, 0.5, random.Random(3))
    assert m1 == m2
    assert sample_node_keep_mask(20, 0.0, random.Random(3)) == [True] * 20
    # A 0.5 mask over 400 draws keeps roughly half (loose band,
    # deterministic seed, so this cannot flake).
    m = sample_node_keep_mask(400, 0.5, random.Random(11))
    assert 150 < sum(m) < 250


def test_grand_rate_zero_forward_is_deterministic_average():
    # At drop_rate 0 the forward is the encoder plus the S2GC
    # averaged propagation, read back directly.
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    model = GraphGRAND(2, hidden_dim=3, K=2, lr=0.0, seed=4,
                       drop_rate=0.0)
    probs, cache = model.forward(g, [0, 1, 2])
    h0 = []
    for v in range(3):
        pre = [sum(w * x for w, x in zip(row, g.features[v])) + b
               for row, b in zip(model.W1, model.b1)]
        h0.append([p if p > 0.0 else 0.0 for p in pre])
    z = averaged_propagation(g, h0, 2)
    for v in range(3):
        for j in range(3):
            approx(cache["z"][v][j], z[v][j])
        logit = sum(w * zj for w, zj in zip(model.w_out, z[v])) + model.b_out
        approx(probs[v], 1.0 / (1.0 + math.exp(-logit)))


def test_grand_train_batch_draws_a_fresh_mask():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=60, ring_size=8)
    labels = {v: g.labels[v] for v in range(g.n)}
    model = GraphGRAND(g.feature_dim, hidden_dim=8, K=2, lr=0.0,
                       seed=1, drop_rate=0.5)
    model.train_batch(g, list(range(20)), labels)
    first = list(model.last_keep_mask_)
    model.train_batch(g, list(range(20)), labels)
    second = list(model.last_keep_mask_)
    assert len(first) == g.n and any(not k for k in first)
    assert first != second
    # predict never drops: two calls agree exactly.
    ids = list(range(10))
    assert model.predict(g, ids) == model.predict(g, ids)


def test_grand_bad_params_rejected():
    for kwargs in ({"K": -1}, {"hidden_dim": 0},
                   {"drop_rate": 1.0}, {"drop_rate": -0.5}):
        try:
            GraphGRAND(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_grand_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = GraphGRAND(2, hidden_dim=3, K=2, lr=0.0, seed=5,
                       drop_rate=0.0)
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

    for j in range(model.hidden_dim):
        for k in range(model.in_dim):
            check(model.gW1[j][k], lambda j=j, k=k: model.W1[j][k],
                  lambda v, j=j, k=k: model.W1[j].__setitem__(k, v))
        check(model.gb1[j], lambda j=j: model.b1[j],
              lambda v, j=j: model.b1.__setitem__(j, v))
        check(model.gw_out[j], lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_grand_checkpoint_round_trip():
    g = Graph(2, 2)
    g.add_edge(0, 1)
    g.set_features(0, [1.0, 0.0])
    g.set_features(1, [0.0, 2.0])
    model = GraphGRAND(2, hidden_dim=4, K=2, seed=3, drop_rate=0.5)
    before = model.predict(g, [0, 1])
    clone = GraphGRAND(2, hidden_dim=4, K=2, seed=9, drop_rate=0.0)
    clone.load_state_dict(model.state_dict())
    after = clone.predict(g, [0, 1])
    approx(before[0], after[0])
    approx(before[1], after[1])


def test_grand_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_grand(g, train_ids, val_ids, hidden_dim=16,
                           K=5, lr=0.5, drop_rate=0.5,
                           batch_size=64, epochs=100, patience=25,
                           seed=7)
    probs = model.predict(g, val_ids)
    y = [g.labels[v] for v in val_ids]
    s = [probs[v] for v in val_ids]
    assert evaluate_all(y, s)["auc"] >= 0.90
