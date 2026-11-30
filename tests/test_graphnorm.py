"""Tests for GraphNorm: hand-computed standardization, the
alpha=0 mean-survival case, numeric gradient checks (including
alpha, gamma and beta), checkpointing, bad-parameter rejection,
and training dynamics on the dense ring."""

import math

from gnn_fraud import (
    Graph,
    GraphGenerator,
    GraphNorm,
    GraphNormGCN,
    evaluate_all,
    graphnorm,
    train_graphnorm,
    train_val_split,
)


def approx(a, b, tol=1e-6):
    assert abs(a - b) < tol, f"{a} != {b}"


def test_graphnorm_standardizes_columns_at_init():
    H = [[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]]
    Y = graphnorm(H)
    for j in range(2):
        col = [row[j] for row in Y]
        approx(sum(col) / 3, 0.0)
        approx(sum(c * c for c in col) / 3, 1.0, tol=1e-4)


def test_graphnorm_hand_computed():
    # Column [1, 3]: mu 2, centered [-1, 1], sigma 1 (plus eps),
    # so the output is essentially [-1, 1].
    Y = graphnorm([[1.0], [3.0]])
    approx(Y[0][0], -1.0, tol=1e-3)
    approx(Y[1][0], 1.0, tol=1e-3)


def test_graphnorm_alpha_zero_keeps_mean():
    # alpha=0: c = H itself, mu survives rescaled by gamma/sigma.
    Y = graphnorm([[1.0], [3.0]], alpha=[0.0])
    assert Y[0][0] > 0 and Y[1][0] > 0
    # Mean of c/sigma is mu/sigma, not zero.
    assert (Y[0][0] + Y[1][0]) / 2 > 0.5


def test_graphnorm_bad_params_rejected():
    try:
        GraphNorm(0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")
    for kwargs in ({"hidden_dim": 0}, {"n_layers": 0}):
        try:
            GraphNormGCN(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_graphnorm_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = GraphNormGCN(2, hidden_dim=3, n_layers=2, lr=0.0, seed=5)
    # Move norm params off their inits so alpha/gamma/beta
    # gradients are exercised away from the symmetric point.
    for norm in model.norms:
        norm.alpha = [a + 0.3 for a in norm.alpha]
        norm.gamma = [a * 1.2 for a in norm.gamma]
        norm.beta = [0.1] * norm.width
    model.train_batch(g, [0, 1, 2, 3], labels)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps)
        plus = _loss(model, g, labels)
        set_(orig - eps)
        minus = _loss(model, g, labels)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-4)

    for li, layer in enumerate(model.layers):
        for i in range(len(layer.W)):
            for j in range(len(layer.W[i])):
                check(layer.gW[i][j],
                      lambda layer=layer, i=i, j=j: layer.W[i][j],
                      lambda v, layer=layer, i=i, j=j: layer.W[i].__setitem__(j, v))
    for norm in model.norms:
        for j in range(norm.width):
            check(norm.galpha[j],
                  lambda norm=norm, j=j: norm.alpha[j],
                  lambda v, norm=norm, j=j: norm.alpha.__setitem__(j, v))
            check(norm.ggamma[j],
                  lambda norm=norm, j=j: norm.gamma[j],
                  lambda v, norm=norm, j=j: norm.gamma.__setitem__(j, v))
            check(norm.gbeta[j],
                  lambda norm=norm, j=j: norm.beta[j],
                  lambda v, norm=norm, j=j: norm.beta.__setitem__(j, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j],
              lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_graphnorm_checkpoint_round_trip():
    model = GraphNormGCN(6, hidden_dim=8, seed=1)
    state = model.state_dict()
    model2 = GraphNormGCN(6, hidden_dim=8, seed=99)
    model2.load_state_dict(state)
    g = Graph(2, 6)
    g.add_edge(0, 1)
    g.set_features(0, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    g.set_features(1, [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    p1 = model.predict(g, [0, 1])
    p2 = model2.predict(g, [0, 1])
    approx(p1[0], p2[0])
    approx(p1[1], p2[1])


def test_graphnorm_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_graphnorm(g, train_ids, val_ids, hidden_dim=16,
                               lr=0.5, batch_size=64, epochs=100,
                               patience=25, seed=7)
    scores = [model.predict(g, [v])[v] for v in val_ids]
    y_true = [g.labels[v] for v in val_ids]
    assert evaluate_all(y_true, scores)["auc"] >= 0.90


def test_graphnorm_alpha_moves_off_init():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_graphnorm(g, train_ids, val_ids, hidden_dim=16,
                               lr=0.5, batch_size=64, epochs=100,
                               patience=25, seed=7)
    moved = any(abs(a - 1.0) > 1e-3
                for norm in model.norms for a in norm.alpha)
    assert moved
