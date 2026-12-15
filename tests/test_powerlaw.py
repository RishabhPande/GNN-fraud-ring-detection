"""Tests for power-law (zeta) diffusion: hand-computed
coefficients (s=1 is the harmonic weights 1/(k+1) normalized,
s=0 is exactly uniform, s=2 is 1/(k+1)^2 normalized), the
exact sum-to-1 for any real s, the heavy tail against a
geometric at matched shallow mass, the closed-form gradient
in s against finite differences of the coefficients, bad
inputs, numeric gradient checks end to end (including s),
checkpointing, and training dynamics on the dense ring."""

import math

from gnn_fraud import (
    Graph,
    GraphGenerator,
    PowerLawDiffusion,
    evaluate_all,
    powerlaw_coeffs,
    powerlaw_coeffs_grad_s,
    train_powerlaw,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_powerlaw_coeffs_hand_computed():
    # s=1, K=3: raw 1, 1/2, 1/3, 1/4, sum 25/12.
    c = powerlaw_coeffs(1.0, 3)
    approx(c[0], 12 / 25)
    approx(c[1], 6 / 25)
    approx(c[2], 4 / 25)
    approx(c[3], 3 / 25)
    approx(sum(c), 1.0)


def test_powerlaw_coeffs_s0_is_uniform():
    c = powerlaw_coeffs(0.0, 10)
    for v in c:
        approx(v, 1.0 / 11)
    approx(sum(c), 1.0)


def test_powerlaw_coeffs_sum_to_one_any_s():
    for s in (-2.0, -0.5, 0.7, 1.0, 3.5):
        approx(sum(powerlaw_coeffs(s, 10)), 1.0)
    # Larger s concentrates on shallow hops; negative s on deep.
    assert powerlaw_coeffs(3.0, 10)[0] > powerlaw_coeffs(1.0, 10)[0]
    assert powerlaw_coeffs(-1.0, 10)[10] > powerlaw_coeffs(1.0, 10)[10]
    assert powerlaw_coeffs(-1.0, 10)[10] > powerlaw_coeffs(-1.0, 10)[0]


def test_powerlaw_tail_is_heavier_than_geometric():
    # Geometric with theta_0 matched to the s=1 power law's
    # theta_0: its deep term is about five times smaller,
    # because the exponential kills what the polynomial keeps.
    pl = powerlaw_coeffs(1.0, 10)
    p = pl[0]
    geo_last = p * (1 - p) ** 10
    assert pl[10] > 4 * geo_last


def test_powerlaw_coeffs_grad_s_finite_difference():
    s, K = 1.3, 8
    grads = powerlaw_coeffs_grad_s(s, K)
    approx(sum(grads), 0.0)
    eps = 1e-7
    for k in range(K + 1):
        numeric = (powerlaw_coeffs(s + eps, K)[k]
                   - powerlaw_coeffs(s - eps, K)[k]) / (2 * eps)
        approx(grads[k], numeric, tol=1e-6)
    # Raising s moves mass off the deep terms and onto k=0.
    assert grads[0] > 0
    assert grads[K] < 0


def test_powerlaw_bad_inputs_rejected():
    for fn in (
        lambda: powerlaw_coeffs(1.0, -1),
        lambda: powerlaw_coeffs_grad_s(1.0, -1),
        lambda: PowerLawDiffusion(6, K=-1),
        lambda: PowerLawDiffusion(6, hidden_dim=0),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_powerlaw_k0_is_encoder_only():
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    model = PowerLawDiffusion(2, hidden_dim=3, K=0, lr=0.0, seed=4)
    probs, cache = model.forward(g, [0, 1, 2])
    for v in range(3):
        for j in range(3):
            approx(cache["z"][v][j], cache["h0"][v][j])


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_powerlaw_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = PowerLawDiffusion(2, hidden_dim=3, K=4, lr=0.0, seed=5)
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
    check(model.gs, lambda: model.s,
          lambda v: setattr(model, "s", v))


def test_powerlaw_checkpoint_round_trip():
    g = Graph(2, 2)
    g.add_edge(0, 1)
    g.set_features(0, [1.0, 0.0])
    g.set_features(1, [0.0, 2.0])
    model = PowerLawDiffusion(2, hidden_dim=4, K=3, seed=3)
    before = model.predict(g, [0, 1])
    clone = PowerLawDiffusion(2, hidden_dim=4, K=3, seed=9)
    clone.load_state_dict(model.state_dict())
    after = clone.predict(g, [0, 1])
    approx(before[0], after[0])
    approx(before[1], after[1])
    approx(clone.decay_exponent(), model.decay_exponent())


def test_powerlaw_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_powerlaw(g, train_ids, val_ids, hidden_dim=16,
                              K=10, lr=0.5, batch_size=64, epochs=100,
                              patience=25, seed=7)
    probs = model.predict(g, val_ids)
    y = [g.labels[v] for v in val_ids]
    s = [probs[v] for v in val_ids]
    assert evaluate_all(y, s)["auc"] >= 0.85
