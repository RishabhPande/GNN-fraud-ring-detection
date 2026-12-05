"""Tests for the Elastic GNN: hand-computed soft-thresholding,
the tau extremes (no smoothing at tau 0, plain low-pass at
large tau), the teleport extreme, preserved-disagreement
readout, numeric gradient checks end to end, checkpointing,
bad-parameter rejection, and training dynamics on the dense
ring."""

import math

from gnn_fraud import (
    ElasticGNN,
    Graph,
    GraphGenerator,
    elastic_step,
    evaluate_all,
    soft_threshold,
    train_elastic,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _two_node_graph():
    g = Graph(2, 1)
    g.add_edge(0, 1)
    g.set_features(0, [1.0])
    g.set_features(1, [3.0])
    return g


def test_soft_threshold_hand_computed():
    approx(soft_threshold(0.5, 0.1), 0.4)
    approx(soft_threshold(-0.5, 0.1), -0.4)
    approx(soft_threshold(0.05, 0.1), 0.0)
    approx(soft_threshold(-0.1, 0.1), 0.0)
    approx(soft_threshold(2.0, 0.0), 2.0)


def test_elastic_step_tau_zero_is_pure_teleport():
    # tau = 0: low + shrunk = H exactly, so the step is
    # (1 - alpha) * H + alpha * H0 with no smoothing.
    g = _two_node_graph()
    out, _, masks = elastic_step(g, [[1.0], [3.0]], [[10.0], [20.0]],
                                 alpha=0.25, tau=0.0)
    approx(out[0][0], 0.75 * 1.0 + 0.25 * 10.0)
    approx(out[1][0], 0.75 * 3.0 + 0.25 * 20.0)
    # Both nodes disagree with their mean (2.0), so both
    # disagreements survive at tau 0.
    assert masks == [[1.0], [1.0]]


def test_elastic_step_large_tau_is_plain_low_pass():
    # tau above every disagreement: shrunk is zero, so the
    # step is (1 - alpha) * S H + alpha * H0. On the two-node
    # graph S collapses both states to their mean, 2.0.
    g = _two_node_graph()
    out, lows, masks = elastic_step(g, [[1.0], [3.0]], [[10.0], [20.0]],
                                    alpha=0.25, tau=10.0)
    approx(lows[0][0], 2.0)
    approx(out[0][0], 0.75 * 2.0 + 0.25 * 10.0)
    approx(out[1][0], 0.75 * 2.0 + 0.25 * 20.0)
    assert masks == [[0.0], [0.0]]


def test_elastic_step_partial_shrink_hand_computed():
    # Node 0: low 2, high -1, tau 0.25 gives shrunk -0.75, so
    # low + shrunk = 1.25 = H - sign(high) * tau.
    g = _two_node_graph()
    out, _, masks = elastic_step(g, [[1.0], [3.0]], [[0.0], [0.0]],
                                 alpha=0.0, tau=0.25)
    approx(out[0][0], 1.25)
    approx(out[1][0], 2.75)
    assert masks == [[1.0], [1.0]]


def test_elastic_step_alpha_one_returns_encoded_state():
    g = _two_node_graph()
    out, _, _ = elastic_step(g, [[1.0], [3.0]], [[10.0], [20.0]],
                             alpha=1.0, tau=0.05)
    approx(out[0][0], 10.0)
    approx(out[1][0], 20.0)


def test_elastic_isolated_node_disagreement_is_zero():
    g = Graph(3, 1)
    g.add_edge(0, 1)
    out, lows, masks = elastic_step(
        g, [[1.0], [3.0], [7.0]], [[0.0], [0.0], [0.0]],
        alpha=0.0, tau=0.05)
    # Node 2 is isolated: low is its own state, high is zero,
    # so nothing survives and the step returns the state.
    approx(lows[2][0], 7.0)
    approx(out[2][0], 7.0)
    assert masks[2] == [0.0]


def test_elastic_bad_params_rejected():
    for kwargs in ({"steps": 0}, {"hidden_dim": 0},
                   {"alpha": -0.1}, {"alpha": 1.1}, {"tau": -0.1}):
        try:
            ElasticGNN(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    for fn in (lambda: soft_threshold(1.0, -0.1),
               lambda: elastic_step(_two_node_graph(), [[1.0]],
                                    [[1.0], [2.0]]),
               lambda: elastic_step(_two_node_graph(), [[1.0], [2.0]],
                                    [[1.0], [2.0]], alpha=2.0)):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_elastic_model_gradient_check():
    # Perturb every parameter and compare with the gradients
    # train_batch accumulates at lr=0.0. The propagation check
    # is the one that matters: a missing mask term, a wrong
    # teleport accumulation, or S applied in the wrong place
    # fails it. Features are chosen so disagreements land on
    # both sides of tau (the soft-threshold kink itself is
    # measure-zero and avoided).
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = ElasticGNN(2, hidden_dim=3, steps=2, lr=0.0, seed=5,
                       alpha=0.2, tau=0.03)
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

    for i in range(len(model.W1)):
        for j in range(len(model.W1[i])):
            check(model.gW1[i][j],
                  lambda i=i, j=j: model.W1[i][j],
                  lambda v, i=i, j=j: model.W1[i].__setitem__(j, v))
    for j in range(model.hidden_dim):
        check(model.gb1[j],
              lambda j=j: model.b1[j],
              lambda v, j=j: model.b1.__setitem__(j, v))
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_elastic_checkpoint_round_trip():
    model = ElasticGNN(6, hidden_dim=8, steps=2, seed=1)
    state = model.state_dict()
    model2 = ElasticGNN(6, hidden_dim=8, steps=2, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict(g, [0, 1])
    p2 = model2.predict(g, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


def test_elastic_preserved_disagreement_in_range():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=50, ring_size=6)
    model = ElasticGNN(g.feature_dim, hidden_dim=8, steps=2, seed=3)
    for v in (0, 10, 49):
        fracs = model.preserved_disagreement(g, v)
        assert len(fracs) == 2
        assert all(0.0 <= f <= 1.0 for f in fracs)
    try:
        model.preserved_disagreement(g, 50)
    except IndexError:
        pass
    else:
        raise AssertionError("expected IndexError")


def test_elastic_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_elastic(g, train_ids, val_ids, hidden_dim=16,
                             steps=2, lr=0.5, batch_size=64, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.85
