"""Tests for FeaStNet: hand-computed kernel assignments (the
uniform zero-assignment start, the M = 1 sum identity), the
isolated-node self-only path, numeric gradient checks at the
layer (including the assignment vectors and the input gradient)
and end to end, checkpointing, bad-parameter rejection, and
training dynamics on the dense ring."""

import math

from gnn_fraud import (
    FeaStLayer,
    Graph,
    GraphFeaSt,
    GraphGenerator,
    evaluate_all,
    softmax_assignments,
    train_feast,
    train_val_split,
)


def approx(a, b, tol=1e-9):
    assert abs(a - b) < tol, f"{a} != {b}"


def _two_node_graph():
    g = Graph(2, 2)
    g.add_edge(0, 1)
    g.set_features(0, [1.0, 0.0])
    g.set_features(1, [0.0, 2.0])
    return g


# ---------------------------------------------------------------------------
# hand-computed assignments and forward passes
# ---------------------------------------------------------------------------


def test_softmax_assignments_hand_computed():
    q = softmax_assignments([0.0, 0.0, 0.0])
    for x in q:
        approx(x, 1.0 / 3.0)
    q = softmax_assignments([math.log(2.0), 0.0])
    approx(q[0], 2.0 / 3.0)
    approx(q[1], 1.0 / 3.0)
    assert softmax_assignments([5.0]) == [1.0]
    try:
        softmax_assignments([])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty logits")


def test_feast_assignments_uniform_at_zero_assignment():
    layer = FeaStLayer(2, 2, num_kernels=3, seed=1)
    layer.A = [[0.0] * 4 for _ in range(3)]
    layer.c = [0.0] * 3
    H = [[1.0, -1.0], [0.5, 2.0]]
    for v in (0, 1):
        for u in (0, 1):
            q = layer.assignments(H, v, u)
            for x in q:
                approx(x, 1.0 / 3.0)


def test_feast_assignments_sum_to_one_off_init():
    layer = FeaStLayer(2, 3, num_kernels=4, seed=2)
    H = [[0.3, -0.7], [1.2, 0.1], [-0.4, 0.9]]
    for v in range(3):
        for u in range(3):
            approx(sum(layer.assignments(H, v, u)), 1.0)


def test_feast_forward_hand_computed():
    # Kernels I and 2I, zero assignment vectors: every pair gets
    # q = [0.5, 0.5], so each message is 0.5 * (I + 2I) h_u =
    # 1.5 h_u, summed over self plus neighbours.
    layer = FeaStLayer(2, 2, num_kernels=2, seed=0)
    layer.W = [
        [[1.0, 0.0], [0.0, 1.0]],
        [[2.0, 0.0], [0.0, 2.0]],
    ]
    layer.A = [[0.0] * 4 for _ in range(2)]
    layer.c = [0.0, 0.0]
    layer.b = [0.0, 0.0]
    g = _two_node_graph()
    out, _ = layer.forward(g, g.features)
    # Node 0: 1.5 * ([1, 0] + [0, 2]) = [1.5, 3.0]; node 1 same sum.
    approx(out[0][0], 1.5)
    approx(out[0][1], 3.0)
    approx(out[1][0], 1.5)
    approx(out[1][1], 3.0)


def test_feast_single_kernel_is_plain_sum():
    # M = 1: the assignment is exactly 1, so the layer is a sum
    # aggregation through the one kernel matrix.
    layer = FeaStLayer(2, 2, num_kernels=1, seed=0)
    layer.W = [[[1.0, 2.0], [0.0, 1.0]]]
    layer.b = [0.5, -0.5]
    g = _two_node_graph()
    out, _ = layer.forward(g, g.features)
    # Sum over self + neighbour of W @ h: h sum is [1, 2];
    # W @ [1, 2] = [5, 2]; plus bias, ReLU: [5.5, 1.5].
    approx(out[0][0], 5.5)
    approx(out[0][1], 1.5)
    approx(out[1][0], 5.5)
    approx(out[1][1], 1.5)


def test_feast_isolated_node_self_only():
    layer = FeaStLayer(2, 2, num_kernels=1, seed=0)
    layer.W = [[[1.0, 0.0], [0.0, 1.0]]]
    layer.b = [0.0, 0.0]
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.set_features(2, [3.0, -1.0])
    out, _ = layer.forward(g, g.features)
    approx(out[2][0], 3.0)
    approx(out[2][1], 0.0)  # ReLU clips the -1 self message


def test_feast_bad_params_rejected():
    for kwargs in ({"in_dim": 0}, {"out_dim": 0}, {"num_kernels": 0}):
        base = {"in_dim": 2, "out_dim": 2}
        base.update(kwargs)
        try:
            FeaStLayer(**base)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")
    for kwargs in ({"hidden_dim": 0}, {"num_kernels": 0}):
        try:
            GraphFeaSt(6, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {kwargs}")


# ---------------------------------------------------------------------------
# gradient checks
# ---------------------------------------------------------------------------


def _layer_loss(layer, g, H, readout):
    out, _ = layer.forward(g, H)
    return sum(readout[v][r] * out[v][r]
               for v in range(g.n) for r in range(layer.out_dim))


def test_feast_layer_gradient_check():
    g = Graph(3, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    H = [[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]]
    readout = [[0.3, -0.6], [0.9, 0.2], [-0.4, 0.7]]
    layer = FeaStLayer(2, 2, num_kernels=2, lr=0.0, seed=4)
    # Move the assignments off their start so the softmax
    # Jacobian is exercised away from symmetry.
    layer.c = [0.3, -0.2]
    out, cache = layer.forward(g, H)
    d_out = [list(row) for row in readout]
    d_H = layer.backward(g, cache, d_out)
    eps = 1e-6

    def check(analytic, get, set_):
        orig = get()
        set_(orig + eps)
        plus = _layer_loss(layer, g, H, readout)
        set_(orig - eps)
        minus = _layer_loss(layer, g, H, readout)
        set_(orig)
        approx(analytic, (plus - minus) / (2 * eps), tol=1e-5)

    for m in range(layer.num_kernels):
        for r in range(layer.out_dim):
            for k in range(layer.in_dim):
                check(layer.gW[m][r][k],
                      lambda m=m, r=r, k=k: layer.W[m][r][k],
                      lambda v, m=m, r=r, k=k:
                      layer.W[m][r].__setitem__(k, v))
        for k in range(2 * layer.in_dim):
            check(layer.gA[m][k],
                  lambda m=m, k=k: layer.A[m][k],
                  lambda v, m=m, k=k: layer.A[m].__setitem__(k, v))
        check(layer.gc[m], lambda m=m: layer.c[m],
              lambda v, m=m: layer.c.__setitem__(m, v))
    for r in range(layer.out_dim):
        check(layer.gb[r], lambda r=r: layer.b[r],
              lambda v, r=r: layer.b.__setitem__(r, v))
    for v in range(g.n):
        for k in range(layer.in_dim):
            check(d_H[v][k], lambda v=v, k=k: H[v][k],
                  lambda val, v=v, k=k: H[v].__setitem__(k, val))


def _loss(model, g, labels):
    probs, _ = model.forward(g, [0, 1, 2, 3])
    total = 0.0
    for v in [0, 1, 2, 3]:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / 4


def test_feast_model_gradient_check():
    g = Graph(4, 2)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    g.set_features(0, [0.5, -1.0])
    g.set_features(1, [1.5, 0.25])
    g.set_features(2, [-0.75, 2.0])
    g.set_features(3, [0.1, 0.4])
    labels = {0: 1, 1: 0, 2: 1, 3: 0}
    model = GraphFeaSt(2, hidden_dim=3, num_kernels=2, lr=0.0, seed=5)
    model.layer1.c = [0.2, -0.1]
    model.layer2.c = [-0.15, 0.25]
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

    for layer, grads in ((model.layer1, model.layer1),
                         (model.layer2, model.layer2)):
        for m in range(layer.num_kernels):
            for r in range(layer.out_dim):
                for k in range(layer.in_dim):
                    check(grads.gW[m][r][k],
                          lambda layer=layer, m=m, r=r, k=k:
                          layer.W[m][r][k],
                          lambda v, layer=layer, m=m, r=r, k=k:
                          layer.W[m][r].__setitem__(k, v))
            for k in range(2 * layer.in_dim):
                check(grads.gA[m][k],
                      lambda layer=layer, m=m, k=k: layer.A[m][k],
                      lambda v, layer=layer, m=m, k=k:
                      layer.A[m].__setitem__(k, v))
            check(grads.gc[m], lambda layer=layer, m=m: layer.c[m],
                  lambda v, layer=layer, m=m: layer.c.__setitem__(m, v))
        for r in range(layer.out_dim):
            check(grads.gb[r], lambda layer=layer, r=r: layer.b[r],
                  lambda v, layer=layer, r=r: layer.b.__setitem__(r, v))
    for j in range(model.hidden_dim):
        check(model.gw_out[j], lambda j=j: model.w_out[j],
              lambda v, j=j: model.w_out.__setitem__(j, v))
    check(model.gb_out, lambda: model.b_out,
          lambda v: setattr(model, "b_out", v))


def test_feast_checkpoint_round_trip():
    g = _two_node_graph()
    model = GraphFeaSt(2, hidden_dim=4, num_kernels=3, seed=3)
    before = model.predict(g, [0, 1])
    clone = GraphFeaSt(2, hidden_dim=4, num_kernels=3, seed=9)
    clone.load_state_dict(model.state_dict())
    after = clone.predict(g, [0, 1])
    approx(before[0], after[0])
    approx(before[1], after[1])


# ---------------------------------------------------------------------------
# training dynamics
# ---------------------------------------------------------------------------


def test_feast_trains_to_high_auc_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_feast(g, train_ids, val_ids, hidden_dim=16,
                           num_kernels=3, lr=0.1, batch_size=64,
                           epochs=60, patience=12, seed=7)
    probs = model.predict(g, val_ids)
    y = [g.labels[v] for v in val_ids]
    s = [probs[v] for v in val_ids]
    assert evaluate_all(y, s)["auc"] >= 0.90
    # The routing does move off the uniform start, and the
    # kernels train off their init.
    ma = model.mean_assignment(g, g.features, layer=1)
    assert max(abs(x - 1.0 / 3.0) for x in ma) > 0.01
    fresh = GraphFeaSt(g.feature_dim, hidden_dim=16, num_kernels=3,
                       seed=7)
    moved = any(
        abs(model.layer1.W[m][r][k] - fresh.layer1.W[m][r][k]) > 1e-6
        for m in range(3) for r in range(16) for k in range(g.feature_dim)
    )
    assert moved
