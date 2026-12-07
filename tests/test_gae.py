"""Tests for the Graph Autoencoder: hand-computed decoder and
encoder values, the link split's no-leakage property, negative
sampling exclusions, numeric gradient checks end to end,
checkpointing, bad-parameter rejection, and held-out link
prediction on the dense ring."""

import math

from gnn_fraud import (
    Graph,
    GraphAutoEncoder,
    GraphGenerator,
    evaluate_all,
    link_score,
    link_split,
    positive_edges,
    sample_negative_edges,
    train_gae,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _two_node_graph():
    g = Graph(2, 1)
    g.add_edge(0, 1)
    g.set_features(0, [1.0])
    g.set_features(1, [3.0])
    return g


# ---------------------------------------------------------------------------
# decoder and split helpers
# ---------------------------------------------------------------------------


def test_gae_link_score_hand_computed():
    # dot([1, 2], [3, -1]) = 1, so the score is sigmoid(1).
    approx(link_score([1.0, 2.0], [3.0, -1.0]),
           1.0 / (1.0 + math.exp(-1.0)))
    # Orthogonal embeddings score exactly 0.5: no direction shared.
    approx(link_score([1.0, 0.0], [0.0, 5.0]), 0.5)


def test_gae_positive_edges_sorted_unique():
    g = Graph(4, 1)
    g.add_edge(2, 0)
    g.add_edge(1, 2)
    g.add_edge(0, 1)
    assert positive_edges(g) == [(0, 1), (0, 2), (1, 2)]


def test_gae_negative_sampling_excludes_edges_and_held_out():
    g = _two_node_graph()
    negs = sample_negative_edges(g, 0, seed=1)
    assert negs == []
    g2 = Graph(6, 1)
    g2.add_edge(0, 1)
    held = {(2, 3)}
    negs = sample_negative_edges(g2, 8, seed=3, exclude=held)
    assert len(negs) == 8
    for pair in negs:
        assert pair != (0, 1) and pair not in held
        assert pair[0] < pair[1]


def test_gae_link_split_removes_val_edges_from_train_graph():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=60, ring_size=8)
    train_g, train_pos, val_pos = link_split(g, val_frac=0.2, seed=7)
    # No leakage: no validation edge is an edge of the training graph,
    # and train + val positives partition the original edge set.
    for u, v in val_pos:
        assert v not in train_g.adj[u]
    assert sorted(train_pos + val_pos) == positive_edges(g)
    assert train_g.n == g.n
    assert train_g.features == g.features
    assert train_g.labels == g.labels


def test_gae_encoder_hand_computed_identity_weights():
    # W1 = W2 = [[1]], biases 0, features [1, 3] on the two-node graph.
    # S_hat collapses both nodes to the mean 2 at every propagation,
    # so h1 = relu(2) = 2 and z = 2 for both nodes, and the only
    # pair scores sigmoid(4).
    g = _two_node_graph()
    model = GraphAutoEncoder(1, hidden_dim=1, emb_dim=1, seed=0)
    model.W1 = [[1.0]]
    model.b1 = [0.0]
    model.W2 = [[1.0]]
    model.b2 = [0.0]
    z = model.embeddings(g)
    approx(z[0][0], 2.0)
    approx(z[1][0], 2.0)
    approx(model.predict_links(g, [(0, 1)])[0],
           1.0 / (1.0 + math.exp(-4.0)))


def test_gae_bad_params_rejected():
    for kwargs in ({"hidden_dim": 0}, {"emb_dim": -1}):
        try:
            GraphAutoEncoder(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    for fn in (lambda: link_score([1.0], [1.0, 2.0]),
               lambda: link_split(_two_node_graph(), val_frac=1.5),
               lambda: sample_negative_edges(_two_node_graph(), -1)):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


# ---------------------------------------------------------------------------
# numeric gradient check
# ---------------------------------------------------------------------------


def _loss(model, g, pairs, labels):
    probs = model.predict_links(g, pairs)
    total = 0.0
    for p, y in zip(probs, labels):
        p = min(max(p, 1e-7), 1.0 - 1e-7)
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / len(pairs)


def test_gae_model_gradient_check():
    # Perturb every encoder parameter and compare with the gradients
    # train_batch accumulates at lr=0.0. The decoder path is the new
    # part: a missing cross term (d_z[v] also gets dl * z_u) or a
    # ReLU mask wrongly applied to the linear second layer fails it.
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    pairs = [(0, 1), (1, 2), (0, 3), (2, 3)]
    labels = [1, 1, 0, 1]
    model = GraphAutoEncoder(2, hidden_dim=3, emb_dim=2, lr=0.0, seed=5)
    model.train_batch(g, pairs, labels)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps)
        plus = _loss(model, g, pairs, labels)
        set_(orig - eps)
        minus = _loss(model, g, pairs, labels)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-5)

    for name in ("W1", "W2"):
        W = getattr(model, name)
        gW = getattr(model, "g" + name)
        for i in range(len(W)):
            for j in range(len(W[i])):
                check(gW[i][j],
                      lambda i=i, j=j, W=W: W[i][j],
                      lambda v, i=i, j=j, W=W: W[i].__setitem__(j, v))
    for name in ("b1", "b2"):
        b = getattr(model, name)
        gb = getattr(model, "g" + name)
        for i in range(len(b)):
            check(gb[i],
                  lambda i=i, b=b: b[i],
                  lambda v, i=i, b=b: b.__setitem__(i, v))


# ---------------------------------------------------------------------------
# checkpointing
# ---------------------------------------------------------------------------


def test_gae_checkpoint_round_trip():
    model = GraphAutoEncoder(6, hidden_dim=8, emb_dim=4, seed=1)
    state = model.state_dict()
    model2 = GraphAutoEncoder(6, hidden_dim=8, emb_dim=4, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict_links(g, [(0, 1)])
    p2 = model2.predict_links(g, [(0, 1)])
    approx(p1[0], p2[0])


# ---------------------------------------------------------------------------
# training dynamics: held-out link prediction
# ---------------------------------------------------------------------------


def test_gae_predicts_held_out_ring_links_on_dense_ring():
    # The headline claim is scoped to where structure exists: the
    # held-out ring-internal links. Background edges in this sparse
    # generator are near-unpredictable from wiring alone (a
    # common-neighbor heuristic scores about 0.69 on them), and the
    # model's all-link AUC sits near 0.60 - so the test pins the
    # ring claim, not a flattering overall number.
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    ring = set(gen.ring_nodes(g))
    train_g, train_pos, val_pos = link_split(g, val_frac=0.2, seed=7)
    model, _ = train_gae(train_g, train_pos, val_pos, hidden_dim=16,
                         emb_dim=16, lr=0.5, epochs=100, patience=25,
                         seed=7, held_out=val_pos)
    val_neg = sample_negative_edges(train_g, len(val_pos), seed=123,
                                    exclude=set(val_pos))
    pairs = list(val_pos) + val_neg
    y_true = [1] * len(val_pos) + [0] * len(val_neg)
    scores = model.predict_links(train_g, pairs)
    assert evaluate_all(y_true, scores)["auc"] >= 0.55
    ring_val = [p for p in val_pos if p[0] in ring and p[1] in ring]
    assert ring_val
    ring_neg = val_neg[:len(ring_val)]
    rpairs = ring_val + ring_neg
    ry = [1] * len(ring_val) + [0] * len(ring_neg)
    rscores = model.predict_links(train_g, rpairs)
    assert evaluate_all(ry, rscores)["auc"] >= 0.90
