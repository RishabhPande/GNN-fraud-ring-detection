"""Tests for DropEdge GCN: hand-computed masked normalization,
the all-keep equivalence with the plain GCN, the empty-mask
self-loop limit, mask sampling, numeric gradient checks under a
fixed mask, checkpointing, bad-parameter rejection, and training
dynamics on the dense ring."""

import math
import random

from gnn_fraud import (
    DropEdgeGCN,
    Graph,
    GraphConvolution,
    GraphGenerator,
    all_edges,
    evaluate_all,
    masked_norm_weights,
    sample_keep_mask,
    train_dropedge,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _path_graph():
    g = Graph(3, 1)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.set_features(0, [1.0])
    g.set_features(1, [2.0])
    g.set_features(2, [4.0])
    return g


# ---------------------------------------------------------------------------
# masks and masked normalization
# ---------------------------------------------------------------------------


def test_all_edges_sorted_unique():
    g = _path_graph()
    assert all_edges(g) == [(0, 1), (1, 2)]


def test_masked_weights_all_keep_hand_computed():
    g = _path_graph()
    # Kept degrees + self-loop: d = (2, 3, 2).
    w = masked_norm_weights(g)
    row0 = dict(w[0])
    approx(row0[0], 0.5)
    approx(row0[1], 1.0 / math.sqrt(6.0))
    row1 = dict(w[1])
    approx(row1[1], 1.0 / 3.0)
    approx(row1[0], 1.0 / math.sqrt(6.0))
    approx(row1[2], 1.0 / math.sqrt(6.0))


def test_masked_weights_drop_one_edge_hand_computed():
    g = _path_graph()
    # Keep only (0, 1): node 2 is left with its self-loop alone,
    # so its row is exactly weight 1 on itself; d = (2, 2, 1).
    w = masked_norm_weights(g, keep=frozenset({(0, 1)}))
    assert [u for u, _ in w[2]] == [2]
    approx(w[2][0][1], 1.0)
    row1 = dict(w[1])
    assert set(row1) == {1, 0}
    approx(row1[1], 0.5)
    approx(row1[0], 0.5)


def test_masked_weights_empty_mask_self_only():
    g = _path_graph()
    w = masked_norm_weights(g, keep=frozenset())
    for v in range(3):
        assert w[v] == [(v, 1.0)]


def test_masked_weights_rejects_non_edge():
    g = _path_graph()
    try:
        masked_norm_weights(g, keep=frozenset({(0, 2)}))
    except ValueError:
        return
    raise AssertionError("expected ValueError for a non-edge mask key")


def test_sample_mask_deterministic_and_bounded():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    m1 = sample_keep_mask(g, 0.8, random.Random(3))
    m2 = sample_keep_mask(g, 0.8, random.Random(3))
    assert m1 == m2
    assert m1 <= set(all_edges(g))
    frac = len(m1) / g.edge_count()
    assert 0.6 < frac < 0.95
    assert sample_keep_mask(g, 1.0, random.Random(3)) == set(all_edges(g))
    assert sample_keep_mask(g, 0.0, random.Random(3)) == frozenset()


def test_dropedge_bad_params_rejected():
    for kwargs in ({"keep_prob": -0.1}, {"keep_prob": 1.5},
                   {"hidden_dim": 0}):
        try:
            DropEdgeGCN(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    try:
        sample_keep_mask(_path_graph(), 2.0, random.Random(0))
    except ValueError:
        return
    raise AssertionError("expected ValueError for keep_prob > 1")


# ---------------------------------------------------------------------------
# limiting equivalences
# ---------------------------------------------------------------------------


def test_all_keep_mask_equals_plain_gcn():
    # Same seed, same init order: with every edge kept, DropEdgeGCN
    # must reproduce the plain GCN's predictions bit for bit.
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=60, ring_size=8)
    de = DropEdgeGCN(g.feature_dim, hidden_dim=8, seed=11)
    gcn = GraphConvolution(g.feature_dim, hidden_dim=8, seed=11)
    keep = frozenset(all_edges(g))
    p_de, _ = de.forward(g, list(range(g.n)), keep=keep)
    p_full, _ = de.forward(g, list(range(g.n)))
    p_gcn = gcn.predict(g, list(range(g.n)))
    for v in range(g.n):
        approx(p_de[v], p_gcn[v], tol=1e-12)
        approx(p_full[v], p_gcn[v], tol=1e-12)


def test_empty_mask_ignores_wiring():
    # Empty mask: only self-loops survive, so deleting every edge
    # from the graph changes no prediction.
    g = _path_graph()
    bare = Graph(3, 1)
    for v, x in enumerate(([1.0], [2.0], [4.0])):
        bare.set_features(v, x)
    model = DropEdgeGCN(1, hidden_dim=4, seed=3)
    empty = frozenset()
    p1, _ = model.forward(g, [0, 1, 2], keep=empty)
    p2, _ = model.forward(bare, [0, 1, 2], keep=empty)
    for v in range(3):
        approx(p1[v], p2[v], tol=1e-12)


# ---------------------------------------------------------------------------
# numeric gradient check under a fixed mask
# ---------------------------------------------------------------------------


def _loss(model, g, labels, keep):
    probs, _ = model.forward(g, [0, 1, 2, 3], keep=keep)
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_dropedge_gradient_check_fixed_mask():
    # Perturb every parameter of both layers and the head with a
    # fixed non-trivial mask and compare against the gradients
    # train_batch accumulates at lr=0.0. A backward that used the
    # unmasked weights, or forgot the mask is symmetric, fails.
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.add_edge(0, 3)
    for v, x in enumerate(([0.5, -1.0], [1.5, 0.25],
                           [-0.75, 2.0], [0.1, 0.4])):
        g.set_features(v, x)
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    keep = frozenset({(0, 1), (2, 3), (0, 3)})
    model = DropEdgeGCN(2, hidden_dim=3, lr=0.0, seed=5)
    model.train_batch(g, [0, 1, 2, 3], labels, keep=keep)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps)
        plus = _loss(model, g, labels, keep)
        set_(orig - eps)
        minus = _loss(model, g, labels, keep)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-5)

    for layer in (model.layer1, model.layer2):
        for i in range(len(layer.W)):
            for j in range(len(layer.W[i])):
                check(layer.gW[i][j],
                      lambda layer=layer, i=i, j=j: layer.W[i][j],
                      lambda v, layer=layer, i=i, j=j:
                      layer.W[i].__setitem__(j, v))
        for i in range(layer.out_dim):
            check(layer.gb[i],
                  lambda layer=layer, i=i: layer.b[i],
                  lambda v, layer=layer, i=i: layer.b.__setitem__(i, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def test_dropedge_checkpoint_round_trip():
    model = DropEdgeGCN(6, hidden_dim=8, seed=1)
    state = model.state_dict()
    model2 = DropEdgeGCN(6, hidden_dim=8, seed=99)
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


def test_dropedge_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_dropedge(g, train_ids, val_ids, hidden_dim=16,
                              keep_prob=0.8, lr=0.5, batch_size=64,
                              epochs=100, patience=25, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.90


def test_dropedge_keep_all_trains_like_gcn():
    # keep_prob=1.0 through the full trainer: still a working GCN.
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_dropedge(g, train_ids, val_ids, hidden_dim=16,
                              keep_prob=1.0, lr=0.5, batch_size=64,
                              epochs=100, patience=25, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.90
