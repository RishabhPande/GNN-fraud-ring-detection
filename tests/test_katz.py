"""Tests for Katz diffusion: hand-computed coefficients and
powers, the unnormalized mass, numeric gradient checks end to
end including the learned logit_beta, checkpointing, bad-parameter
rejection, and training dynamics on the dense ring."""

import math

from gnn_fraud import (
    Graph,
    GraphGenerator,
    KatzDiffusion,
    diffusion_powers_katz,
    evaluate_all,
    katz_coeffs,
    train_katz,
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


def test_katz_coeffs_hand_computed_and_unnormalized():
    c = katz_coeffs(0.5, 2)
    approx(c[0], 1.0); approx(c[1], 0.5); approx(c[2], 0.25)
    # Mass is (1 - beta^(K+1)) / (1 - beta), NOT 1: that is the point.
    approx(sum(katz_coeffs(0.5, 5)), (1 - 0.5 ** 6) / 0.5)
    assert sum(katz_coeffs(0.5, 5)) > 1.9
    assert katz_coeffs(0.5, 0) == [1.0]


def test_katz_powers_two_node_swap():
    g = _two_node_graph()
    powers = diffusion_powers_katz(g, [[1.0], [3.0]], 2)
    approx(powers[1][0][0], 3.0); approx(powers[1][1][0], 1.0)
    approx(powers[2][0][0], 1.0); approx(powers[2][1][0], 3.0)


def test_katz_isolated_node_gets_no_walk_mass():
    g = Graph(3, 1)
    g.add_edge(0, 1)
    powers = diffusion_powers_katz(g, [[1.0], [3.0], [7.0]], 3)
    for k in range(1, 4):
        approx(powers[k][2][0], 0.0)


def test_katz_k0_is_encoder_only():
    g = _two_node_graph()
    g2 = Graph(2, 1)
    g2.set_features(0, [1.0]); g2.set_features(1, [3.0])
    m = KatzDiffusion(1, hidden_dim=4, K=0, seed=3)
    p1, p2 = m.predict(g, [0, 1]), m.predict(g2, [0, 1])
    approx(p1[0], p2[0]); approx(p1[1], p2[1])


def test_katz_bad_params_rejected():
    for kwargs in ({"K": -1}, {"hidden_dim": 0}, {"beta_init": 0.0},
                   {"beta_init": 1.0}, {"beta_init": 1.5}):
        try:
            KatzDiffusion(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    for fn in (lambda: katz_coeffs(0.0, 2), lambda: katz_coeffs(1.0, 2),
               lambda: katz_coeffs(0.5, -1)):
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


def test_katz_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1); g.add_edge(1, 2); g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0]); g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0]); g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = KatzDiffusion(2, hidden_dim=3, K=3, lr=0.0, seed=5,
                          beta_init=0.4)
    model.train_batch(g, [0, 1, 2, 3], labels)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps); plus = _loss(model, g, labels)
        set_(orig - eps); minus = _loss(model, g, labels)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-5)

    for i in range(len(model.W1)):
        for j in range(len(model.W1[i])):
            check(model.gW1[i][j], lambda i=i, j=j: model.W1[i][j],
                  lambda v, i=i, j=j: model.W1[i].__setitem__(j, v))
    for i in range(model.hidden_dim):
        check(model.gb1[i], lambda i=i: model.b1[i],
              lambda v, i=i: model.b1.__setitem__(i, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j], lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))
    check(model.glogit_beta, lambda: model.logit_beta,
          lambda v: setattr(model, "logit_beta", v))


def test_katz_checkpoint_round_trip():
    model = KatzDiffusion(6, hidden_dim=8, K=3, seed=1)
    state = model.state_dict()
    model2 = KatzDiffusion(6, hidden_dim=8, K=3, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1, p2 = model.predict(g, [0, 1]), model2.predict(g, [0, 1])
    approx(p1[0], p2[0]); approx(p1[1], p2[1])
    approx(model.attenuation_beta(), model2.attenuation_beta())


def test_katz_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_katz(g, train_ids, val_ids, hidden_dim=16, K=10,
                          lr=0.5, batch_size=64, epochs=100,
                          patience=25, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.85
