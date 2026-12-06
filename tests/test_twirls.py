"""Tests for TWIRLS-style energy propagation: hand-computed
descent steps, the isolated-node fidelity identity, numeric
gradient checks end to end, checkpointing, bad-parameter
rejection, and training dynamics on the dense ring."""

import math

from gnn_fraud import (
    Graph,
    GraphGenerator,
    TWIRLS,
    energy_propagation,
    evaluate_all,
    train_twirls,
    train_val_split,
    twirls_step,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _two_node_graph():
    g = Graph(2, 1)
    g.add_edge(0, 1)
    g.set_features(0, [1.0])
    g.set_features(1, [3.0])
    return g


def test_twirls_step_two_node_hand_computed():
    g = _two_node_graph()
    # S swaps the two states (degrees 1 and 1), so D H is
    # [1 - 3, 3 - 1] = [-2, 2]. At step 0.5, lam 1.0 the
    # fidelity gradient is zero at H = H0, so one step gives
    # [1 - 0.5 * (-2), 3 - 0.5 * 2] = [2, 2]: the mean.
    out = twirls_step(g, [[1.0], [3.0]], [[1.0], [3.0]])
    approx(out[0][0], 2.0)
    approx(out[1][0], 2.0)


def test_twirls_propagation_converges_to_energy_minimiser():
    g = _two_node_graph()
    # The fixed point solves (H - H0) + (I - S) H = 0:
    # 2 h0 - h1 = 1 and -h0 + 2 h1 = 3, so h = [5/3, 7/3].
    # The mean [2, 2] is only the first step: fidelity then
    # pulls each node back toward its own state.
    out = energy_propagation(g, [[1.0], [3.0]], 60)
    approx(out[0][0], 5.0 / 3.0, tol=1e-6)
    approx(out[1][0], 7.0 / 3.0, tol=1e-6)


def test_twirls_isolated_node_keeps_own_state():
    g = Graph(3, 1)
    g.add_edge(0, 1)
    # Node 2 is isolated: no Dirichlet term, and fidelity
    # descent from its own state goes nowhere, so every step
    # keeps it exactly, where a naive I - S would decay it.
    out = energy_propagation(g, [[1.0], [3.0], [7.0]], 4)
    approx(out[2][0], 7.0)


def test_twirls_steps_zero_returns_copy():
    g = _two_node_graph()
    h0 = [[1.0], [3.0]]
    out = energy_propagation(g, h0, 0)
    assert out == h0
    out[0][0] = 99.0
    assert h0[0][0] == 1.0


def test_twirls_steps_zero_model_ignores_graph():
    g = _two_node_graph()
    g2 = Graph(2, 1)
    g2.set_features(0, [1.0])
    g2.set_features(1, [3.0])
    model = TWIRLS(1, hidden_dim=4, steps=0, seed=3)
    p1 = model.predict(g, [0, 1])
    p2 = model.predict(g2, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


def test_twirls_lam_zero_is_fidelity_only():
    # lam = 0 removes the Dirichlet term, so propagation from
    # H0 is the identity no matter the wiring.
    g = _two_node_graph()
    out = energy_propagation(g, [[1.0], [3.0]], 3, lam=0.0)
    approx(out[0][0], 1.0)
    approx(out[1][0], 3.0)


def test_twirls_bad_params_rejected():
    for kwargs in ({"steps": -1}, {"hidden_dim": 0},
                   {"step_size": 0.0}, {"step_size": 1.5},
                   {"lam": -0.1}):
        try:
            TWIRLS(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    for fn in (lambda: energy_propagation(_two_node_graph(),
                                          [[1.0], [2.0]], -1),
               lambda: twirls_step(_two_node_graph(), [[1.0], [2.0]],
                                   [[1.0], [2.0]], step_size=0.0),
               lambda: twirls_step(_two_node_graph(), [[1.0]],
                                   [[1.0], [2.0]])):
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


def test_twirls_model_gradient_check():
    # Perturb every parameter (encoder and head; the energy
    # propagation has none) and compare with the gradients
    # train_batch accumulates at lr = 0.0. The encoder check
    # is the one that matters: its gradient must run the same
    # energy-step operator backwards, fidelity injections
    # included, and a missing injection term fails it.
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = TWIRLS(2, hidden_dim=3, steps=3, lr=0.0, seed=5)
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
    for i in range(model.hidden_dim):
        check(model.gb1[i],
              lambda i=i: model.b1[i],
              lambda v, i=i: model.b1.__setitem__(i, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_twirls_checkpoint_round_trip():
    model = TWIRLS(6, hidden_dim=8, steps=3, seed=1)
    state = model.state_dict()
    model2 = TWIRLS(6, hidden_dim=8, steps=3, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict(g, [0, 1])
    p2 = model2.predict(g, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


def test_twirls_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_twirls(g, train_ids, val_ids, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.90
