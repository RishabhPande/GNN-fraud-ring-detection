"""Tests for logarithmic diffusion: hand-computed coefficients
(s=1, K=2 is 1, 1/(1+log 2), 1/(1+log 3) normalized), the exact
sum-to-1 for any s >= 0, s=0 exactly uniform, the very heavy tail
against harmonic and inverse-square-root diffusion, the
closed-form gradient in log s against finite differences of the
coefficients, bad inputs, numeric gradient checks end to end
(including log s), checkpointing, and training dynamics on the
dense ring."""

import math

from gnn_fraud import (
    Graph,
    GraphGenerator,
    LogDiffusion,
    evaluate_all,
    logdiff_coeffs,
    logdiff_coeffs_grad_log_s,
    logdiff_raw,
    train_logdiff,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_logdiff_coeffs_hand_computed():
    raw = [1.0, 1.0 / (1.0 + math.log(2.0)), 1.0 / (1.0 + math.log(3.0))]
    total = sum(raw)
    c = logdiff_coeffs(1.0, 2)
    for got, want in zip(c, raw):
        approx(got, want / total)
    approx(sum(c), 1.0)
    approx(logdiff_raw(1.0, 2)[1], raw[1])
    approx(logdiff_raw(1.0, 2)[2], raw[2])


def test_logdiff_coeffs_s0_is_uniform():
    c = logdiff_coeffs(0.0, 10)
    for v in c:
        approx(v, 1.0 / 11)
    approx(sum(c), 1.0)


def test_logdiff_coeffs_sum_to_one_any_s():
    for s in (0.0, 0.01, 0.05, 0.1, 1.0, 10.0):
        approx(sum(logdiff_coeffs(s, 10)), 1.0)
    assert logdiff_coeffs(1.0, 10)[0] > logdiff_coeffs(0.05, 10)[0]
    assert logdiff_coeffs(0.01, 10)[10] > logdiff_coeffs(0.1, 10)[10]


def test_logdiff_tail_falls_slower_than_harmonic_and_invsqrt():
    from gnn_fraud import harmonic_coeffs, invsqrt_coeffs
    lg = logdiff_coeffs(1.0, 10)
    harm = harmonic_coeffs(1.0, 10)
    assert lg[10] / lg[0] > harm[10] / harm[0]
    # Against the inverse square root the crossover comes later:
    # at k = 100 the log tail (1 / (1 + log 101), about 0.178 of
    # the head) is well above the inverse square root (101 ** -0.5,
    # about 0.100), because log grows slower than any power.
    lg100 = logdiff_coeffs(1.0, 100)
    inv100 = invsqrt_coeffs(1.0, 100)
    assert lg100[100] / lg100[0] > inv100[100] / inv100[0]
    approx(logdiff_raw(1.0, 10)[10], 1.0 / (1.0 + math.log(11.0)))


def test_logdiff_coeffs_grad_log_s_finite_difference():
    log_s, K = math.log(0.07), 8
    grads = logdiff_coeffs_grad_log_s(log_s, K)
    approx(sum(grads), 0.0)
    eps = 1e-7
    for k in range(K + 1):
        numeric = (logdiff_coeffs(math.exp(log_s + eps), K)[k]
                   - logdiff_coeffs(math.exp(log_s - eps), K)[k]) / (2 * eps)
        approx(grads[k], numeric, tol=1e-6)
    assert grads[0] > 0
    assert grads[K] < 0


def test_logdiff_bad_inputs_rejected():
    for fn in (
        lambda: logdiff_coeffs(1.0, -1),
        lambda: logdiff_coeffs(-1.0, 3),
        lambda: logdiff_coeffs_grad_log_s(0.0, -1),
        lambda: LogDiffusion(6, K=-1),
        lambda: LogDiffusion(6, hidden_dim=0),
        lambda: LogDiffusion(6, s_init=0.0),
        lambda: LogDiffusion(6, s_init=-1.0),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_logdiff_k0_is_encoder_only():
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    model = LogDiffusion(2, hidden_dim=3, K=0, lr=0.0, seed=4)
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


def test_logdiff_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = LogDiffusion(2, hidden_dim=3, K=4, lr=0.0, seed=5)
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
    check(model.glog_s, lambda: model.log_s,
          lambda v: setattr(model, "log_s", v))


def test_logdiff_checkpoint_round_trip():
    g = Graph(2, 2)
    g.add_edge(0, 1)
    g.set_features(0, [1.0, 0.0])
    g.set_features(1, [0.0, 2.0])
    model = LogDiffusion(2, hidden_dim=4, K=3, seed=3)
    before = model.predict(g, [0, 1])
    clone = LogDiffusion(2, hidden_dim=4, K=3, seed=9)
    clone.load_state_dict(model.state_dict())
    after = clone.predict(g, [0, 1])
    approx(before[0], after[0])
    approx(before[1], after[1])
    approx(clone.scale(), model.scale())


def test_logdiff_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_logdiff(g, train_ids, val_ids, hidden_dim=16,
                             K=10, lr=0.5, batch_size=64, epochs=100,
                             patience=25, seed=7)
    probs = model.predict(g, val_ids)
    y = [g.labels[v] for v in val_ids]
    s = [probs[v] for v in val_ids]
    assert evaluate_all(y, s)["auc"] >= 0.85
