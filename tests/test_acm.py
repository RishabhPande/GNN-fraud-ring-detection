"""Tests for ACM-GCN: hand-computed channel mixing, the
low-pass and identity extremes, the uniform start, per-node
mixing weights that sum to one, numeric gradient checks end to
end, checkpointing, bad-parameter rejection, and training
dynamics on the dense ring."""

import math

from gnn_fraud import (
    ACMGCN,
    Graph,
    GraphGenerator,
    channel_mix,
    evaluate_all,
    mix_channels,
    train_acm,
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


def test_acm_channel_mix_hand_computed():
    # h = 2, low = 0: high = 2, so the mix with weights
    # (0.25, 0.25, 0.5) is 0.25*0 + 0.25*2 + 0.5*2 = 1.5.
    out = channel_mix([2.0], [0.0], [0.25, 0.25, 0.5])
    approx(out[0], 1.5)


def test_acm_channel_mix_low_pass_extreme_is_the_mean():
    # Weights (1, 0, 0) return the low-pass channel exactly:
    # on the two-node graph S_hat collapses both states to
    # their mean, 2.0.
    g = _two_node_graph()
    M = [[0.0], [0.0], [0.0]]
    out, alphas, lows = mix_channels(g, [[1.0], [3.0]], M,
                                     [10.0, -10.0, -10.0])
    approx(lows[0][0], 2.0)
    approx(out[0][0], 2.0, tol=1e-4)
    approx(out[1][0], 2.0, tol=1e-4)


def test_acm_channel_mix_identity_extreme_ignores_graph():
    # Weights (0, 0, 1) return the node's own state exactly,
    # so the graph changes nothing.
    g = _two_node_graph()
    M = [[0.0], [0.0], [0.0]]
    out, _, _ = mix_channels(g, [[1.0], [3.0]], M,
                             [-10.0, -10.0, 10.0])
    approx(out[0][0], 1.0, tol=1e-4)
    approx(out[1][0], 3.0, tol=1e-4)


def test_acm_uniform_start_mix():
    # Zero mixing parameters give the uniform mix (1/3, 1/3,
    # 1/3) at every node, and the mixed state is the average
    # of low, high and identity.
    g = _two_node_graph()
    M = [[0.0], [0.0], [0.0]]
    out, alphas, lows = mix_channels(g, [[1.0], [3.0]], M,
                                     [0.0, 0.0, 0.0])
    for a in alphas:
        for c in range(3):
            approx(a[c], 1.0 / 3.0)
    # Node 0: low 2, high -1, identity 1, mean 2/3.
    approx(out[0][0], 2.0 / 3.0)
    # Node 1: low 2, high 1, identity 3, mean 2.
    approx(out[1][0], 2.0)


def test_acm_channel_weights_sum_to_one():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=50, ring_size=6)
    model = ACMGCN(g.feature_dim, hidden_dim=8, steps=2, seed=3)
    for v in (0, 10, 49):
        weights = model.channel_weights(g, v)
        assert len(weights) == 2
        for step_weights in weights:
            assert len(step_weights) == 3
            approx(sum(step_weights), 1.0)
            assert all(0.0 <= w <= 1.0 for w in step_weights)


def test_acm_isolated_node_low_pass_is_own_state():
    g = Graph(3, 1)
    g.add_edge(0, 1)
    M = [[0.0], [0.0], [0.0]]
    out, _, lows = mix_channels(g, [[1.0], [3.0], [7.0]], M,
                                [0.0, 0.0, 0.0])
    # Node 2 is isolated: low is its own state, high is zero,
    # so the uniform mix is (7 + 0 + 7) / 3.
    approx(lows[2][0], 7.0)
    approx(out[2][0], 14.0 / 3.0)


def test_acm_bad_params_rejected():
    for kwargs in ({"steps": 0}, {"hidden_dim": 0}):
        try:
            ACMGCN(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    for fn in (lambda: channel_mix([1.0], [1.0], [0.5, 0.5]),
               lambda: mix_channels(_two_node_graph(), [[1.0]],
                                    [[0.0]] * 3, [0.0] * 3)):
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


def test_acm_model_gradient_check():
    # Perturb every parameter, including the per-step mixing
    # matrices, and compare with the gradients train_batch
    # accumulates at lr=0.0. The mixing check is the one that
    # matters: a missing softmax term or a wrong sign on the
    # high-pass branch fails it.
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = ACMGCN(2, hidden_dim=3, steps=2, lr=0.0, seed=5)
    # Move the mixing matrices off their zero start so the
    # softmax gradients are not all symmetric.
    model.M[0][0][0] = 0.3
    model.M[0][1][1] = -0.2
    model.M[1][2][0] = 0.15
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
    for s in range(model.steps):
        for c in range(3):
            for j in range(model.hidden_dim):
                check(model.gM[s][c][j],
                      lambda s=s, c=c, j=j: model.M[s][c][j],
                      lambda v, s=s, c=c, j=j:
                      model.M[s][c].__setitem__(j, v))
            check(model.gb_m[s][c],
                  lambda s=s, c=c: model.b_m[s][c],
                  lambda v, s=s, c=c: model.b_m[s].__setitem__(c, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_acm_checkpoint_round_trip():
    model = ACMGCN(6, hidden_dim=8, steps=2, seed=1)
    state = model.state_dict()
    model2 = ACMGCN(6, hidden_dim=8, steps=2, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict(g, [0, 1])
    p2 = model2.predict(g, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


def test_acm_channel_weights_move_in_training():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_acm(g, train_ids, val_ids, hidden_dim=16,
                         steps=2, lr=0.5, batch_size=64, seed=7)
    # At the zero start every weight is exactly 1/3. After
    # training at least one node's mix must have moved off
    # uniform, otherwise the mixing matrices never trained.
    moved = False
    for v in val_ids:
        for step_weights in model.channel_weights(g, v):
            if any(abs(w - 1.0 / 3.0) > 0.01 for w in step_weights):
                moved = True
    assert moved


def test_acm_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_acm(g, train_ids, val_ids, hidden_dim=16,
                         steps=2, lr=0.5, batch_size=64, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.85
