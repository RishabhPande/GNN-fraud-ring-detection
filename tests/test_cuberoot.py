"""Tests for cube-root diffusion: hand-computed
coefficients (s=1, K=2 is 1, 2**(-1/3), 3**(-1/3) normalized),
the exact sum-to-1 for any s >= 0, s=0 exactly uniform, the
heavier tail against the inverse-square-root shape, the
closed-form gradient in log s against finite differences of
the coefficients, bad inputs, numeric gradient checks end to
end (including log s), checkpointing, and training dynamics
on the dense ring."""

import math

from gnn_fraud import (
    CubeRootDiffusion,
    Graph,
    GraphGenerator,
    evaluate_all,
    cuberoot_coeffs,
    cuberoot_coeffs_grad_log_s,
    cuberoot_raw,
    train_cuberoot,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_cuberoot_coeffs_hand_computed():
    # s=1, K=2: raw 1, 2**(-1/3), 3**(-1/3).
    raw = [1.0, 2.0 ** (-1.0/3.0), 3.0 ** (-1.0/3.0)]
    total = sum(raw)
    c = cuberoot_coeffs(1.0, 2)
    for got, want in zip(c, raw):
        approx(got, want / total)
    approx(sum(c), 1.0)
    approx(cuberoot_raw(1.0, 2)[1], 2.0 ** (-1.0/3.0))
    approx(cuberoot_raw(1.0, 2)[2], 3.0 ** (-1.0/3.0))


def test_cuberoot_coeffs_s0_is_uniform():
    c = cuberoot_coeffs(0.0, 10)
    for v in c:
        approx(v, 1.0 / 11)
    approx(sum(c), 1.0)


def test_cuberoot_coeffs_sum_to_one_any_s():
    for s in (0.0, 0.01, 0.05, 0.1, 1.0, 10.0):
        approx(sum(cuberoot_coeffs(s, 10)), 1.0)
    assert cuberoot_coeffs(1.0, 10)[0] > cuberoot_coeffs(0.05, 10)[0]
    assert cuberoot_coeffs(0.01, 10)[10] > cuberoot_coeffs(0.1, 10)[10]


def test_cuberoot_tail_falls_slower_than_invsqrt():
    # At s=1 the cuberoot k=10 raw weight is 11**(-1/3) of the
    # head, against the inverse square root's 1/sqrt(11).
    from gnn_fraud import invsqrt_coeffs
    g = cuberoot_coeffs(1.0, 10)
    inv = invsqrt_coeffs(1.0, 10)
    assert g[10] / g[0] > 1.3 * (inv[10] / inv[0])
    approx(cuberoot_raw(1.0, 10)[10], 11.0 ** (-1.0/3.0))


def test_cuberoot_coeffs_grad_log_s_finite_difference():
    log_s, K = math.log(0.07), 8
    grads = cuberoot_coeffs_grad_log_s(log_s, K)
    approx(sum(grads), 0.0)
    eps = 1e-7
    for k in range(K + 1):
        numeric = (cuberoot_coeffs(math.exp(log_s + eps), K)[k]
                   - cuberoot_coeffs(math.exp(log_s - eps), K)[k]) / (2 * eps)
        approx(grads[k], numeric, tol=1e-6)
    # Raising s moves mass onto k=0 and off the deep terms.
    assert grads[0] > 0
    assert grads[K] < 0


def test_cuberoot_bad_inputs_rejected():
    for fn in (
        lambda: cuberoot_coeffs(1.0, -1),
        lambda: cuberoot_coeffs(-1.0, 3),
        lambda: cuberoot_coeffs_grad_log_s(0.0, -1),
        lambda: CubeRootDiffusion(6, K=-1),
        lambda: CubeRootDiffusion(6, hidden_dim=0),
        lambda: CubeRootDiffusion(6, s_init=0.0),
        lambda: CubeRootDiffusion(6, s_init=-1.0),
    ):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_cuberoot_k0_is_encoder_only():
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    model = CubeRootDiffusion(2, hidden_dim=3, K=0, lr=0.0, seed=4)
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


def test_cuberoot_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = CubeRootDiffusion(2, hidden_dim=3, K=4, lr=0.0, seed=5)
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


def test_cuberoot_checkpoint_round_trip():
    g = Graph(2, 2)
    g.add_edge(0, 1)
    g.set_features(0, [1.0, 0.0])
    g.set_features(1, [0.0, 2.0])
    model = CubeRootDiffusion(2, hidden_dim=4, K=3, seed=3)
    before = model.predict(g, [0, 1])
    clone = CubeRootDiffusion(2, hidden_dim=4, K=3, seed=9)
    clone.load_state_dict(model.state_dict())
    after = clone.predict(g, [0, 1])
    approx(before[0], after[0])
    approx(before[1], after[1])
    approx(clone.scale(), model.scale())


def test_cuberoot_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_cuberoot(g, train_ids, val_ids, hidden_dim=16,
                              K=10, lr=0.5, batch_size=64, epochs=100,
                              patience=25, seed=7)
    probs = model.predict(g, val_ids)
    y = [g.labels[v] for v in val_ids]
    s = [probs[v] for v in val_ids]
    assert evaluate_all(y, s)["auc"] >= 0.85
