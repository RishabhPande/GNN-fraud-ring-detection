"""Tests for negative-binomial diffusion: hand-computed
coefficients (r=2, p=0.5: theta_k = (k+1) / 2^(k+2) before the
tail), the exact sum-to-1 with the tail convention, r=1
reducing to the geometric shape, the polynomial prefactor
shifting mass to longer hops at the same decay, the
closed-form logit gradient
against finite differences of the coefficients, bad inputs,
numeric gradient checks end to end (including logit_p),
checkpointing, and training dynamics on the dense ring."""

import math

from gnn_fraud import (
    Graph,
    GraphGenerator,
    NBDiffusion,
    evaluate_all,
    nb_coeffs,
    nb_coeffs_grad_logit,
    train_nb,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_nb_coeffs_hand_computed():
    # r=2, p=0.5: theta_k = (k+1) * 0.25 * 0.5^k for k < K.
    c = nb_coeffs(0.5, 10, r=2)
    approx(c[0], 0.25)
    approx(c[1], 0.25)
    approx(c[2], 0.1875)
    approx(c[3], 0.125)
    approx(sum(c), 1.0)
    # The tail term carries strictly more than its raw value.
    raw_last = 11 * 0.25 * 0.5 ** 10
    assert c[10] > raw_last


def test_nb_coeffs_r1_is_geometric():
    # r=1: theta_k = p (1-p)^k for k < K, tail on K.
    p, K = 0.3, 6
    c = nb_coeffs(p, K, r=1)
    for k in range(K):
        approx(c[k], p * (1 - p) ** k)
    approx(sum(c), 1.0)
    approx(c[K], (1 - p) ** K)


def test_nb_prefactor_shifts_mass_to_longer_hops():
    # Same per-hop decay (1 - p) = 0.6 for both: the geometric
    # at p=0.4 is 0.4 * 0.6^k; NB r=2 divides that shape by a
    # growing (k+1) prefactor after normalization, so its mass
    # sits at longer hops and its mean is r times the
    # geometric's (3.0 vs 1.5 before truncation).
    nb = nb_coeffs(0.4, 10, r=2)
    geo = nb_coeffs(0.4, 10, r=1)
    assert nb[0] < geo[0]
    assert nb[9] > geo[9]
    mean_nb = sum(k * c for k, c in enumerate(nb))
    mean_geo = sum(k * c for k, c in enumerate(geo))
    assert mean_nb > mean_geo


def test_nb_coeffs_grad_logit_finite_difference():
    p, K, r = 0.4, 8, 2
    grads = nb_coeffs_grad_logit(p, K, r)
    approx(sum(grads), 0.0)
    eps = 1e-7
    logit = math.log(p / (1 - p))
    for k in range(K + 1):
        def coeff_at(a):
            pp = 1.0 / (1.0 + math.exp(-a))
            return nb_coeffs(pp, K, r)[k]
        numeric = (coeff_at(logit + eps) - coeff_at(logit - eps)) / (2 * eps)
        approx(grads[k], numeric, tol=1e-5)


def test_nb_bad_inputs_rejected():
    for fn in (
        lambda: nb_coeffs(0.0, 5),
        lambda: nb_coeffs(1.0, 5),
        lambda: nb_coeffs(0.5, -1),
        lambda: nb_coeffs(0.5, 5, r=0),
        lambda: NBDiffusion(6, p_init=1.0),
        lambda: NBDiffusion(6, K=-1),
        lambda: NBDiffusion(6, hidden_dim=0),
        lambda: NBDiffusion(6, r=0),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_nb_k0_is_encoder_only():
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    model = NBDiffusion(2, hidden_dim=3, K=0, lr=0.0, seed=4)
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


def test_nb_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = NBDiffusion(2, hidden_dim=3, K=4, lr=0.0, seed=5)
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
    check(model.glogit_p, lambda: model.logit_p,
          lambda v: setattr(model, "logit_p", v))


def test_nb_checkpoint_round_trip():
    g = Graph(2, 2)
    g.add_edge(0, 1)
    g.set_features(0, [1.0, 0.0])
    g.set_features(1, [0.0, 2.0])
    model = NBDiffusion(2, hidden_dim=4, K=3, seed=3)
    before = model.predict(g, [0, 1])
    clone = NBDiffusion(2, hidden_dim=4, K=3, seed=9)
    clone.load_state_dict(model.state_dict())
    after = clone.predict(g, [0, 1])
    approx(before[0], after[0])
    approx(before[1], after[1])
    approx(clone.success_probability(), model.success_probability())


def test_nb_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_nb(g, train_ids, val_ids, hidden_dim=16,
                        K=10, lr=0.5, batch_size=64, epochs=100,
                        patience=25, seed=7)
    probs = model.predict(g, val_ids)
    y = [g.labels[v] for v in val_ids]
    s = [probs[v] for v in val_ids]
    assert evaluate_all(y, s)["auc"] >= 0.85
    assert 0.0 < model.success_probability() < 1.0
