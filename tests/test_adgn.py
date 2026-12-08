"""Tests for the ADGN anti-symmetric propagation: the exact
anti-symmetry of K = W - W^T, the hand-computed step, the
identity extreme (W = 0 and gamma = 0 is a graph-shaped
no-op), the zero-W damping case, the step-displacement
readout, numeric gradient checks end to end, checkpointing,
bad-parameter rejection, and training dynamics on the dense
ring."""

import math

from gnn_fraud import (
    AntiSymmetricGNN,
    Graph,
    GraphGenerator,
    adgn_step,
    antisymmetric_part,
    evaluate_all,
    train_adgn,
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


def test_antisymmetric_part_exact():
    W = [[1.0, 2.0, -1.0], [0.5, 3.0, 4.0], [2.0, -2.0, 0.0]]
    K = antisymmetric_part(W)
    for i in range(3):
        approx(K[i][i], 0.0)
        for j in range(3):
            approx(K[i][j], -K[j][i])
    approx(K[0][1], 1.5)
    approx(K[0][2], -3.0)
    approx(K[1][2], 6.0)


def test_antisymmetric_part_rejects_non_square():
    try:
        antisymmetric_part([[1.0, 2.0]])
    except ValueError:
        return
    raise AssertionError("non-square W not rejected")


def test_adgn_step_zero_W_zero_gamma_is_identity():
    # K = 0 and gamma = 0: U = 0, tanh(0) = 0, so the step
    # returns H bit-for-bit, on any graph.
    g = _two_node_graph()
    H = [[1.0, -2.0], [3.0, 0.5]]
    out, _, Y = adgn_step(g, H, [[0.0, 0.0], [0.0, 0.0]],
                          step_size=0.5, gamma=0.0)
    assert out == H
    assert Y == [[0.0, 0.0], [0.0, 0.0]]


def test_adgn_step_zero_W_with_gamma_is_pure_damping():
    # K = 0: U = -gamma * H, no neighbour enters at all, so
    # both nodes move by eps * tanh(-gamma * H) alone.
    g = _two_node_graph()
    H = [[1.0], [-2.0]]
    out, _, _ = adgn_step(g, H, [[0.0]], step_size=0.5, gamma=0.25)
    approx(out[0][0], 1.0 + 0.5 * math.tanh(-0.25))
    approx(out[1][0], -2.0 + 0.5 * math.tanh(0.5))


def test_adgn_step_hand_computed():
    # Two nodes, width 2. Degrees with self-loops are 2 and
    # 2, so S swaps-and-averages: A = [[H1], [H0]] scaled by
    # (1/2 self + 1/2 neighbour) = the plain mean of the pair.
    # H = [[1, 0], [0, 1]] gives A = [[0.5, 0.5], [0.5, 0.5]].
    # W = [[0, 1], [0, 0]] gives K = [[0, 1], [-1, 0]], so
    # U_v = A_v @ K^T = [A_v1, -A_v0] = [0.5, -0.5] at gamma 0.
    g = _two_node_graph()
    H = [[1.0, 0.0], [0.0, 1.0]]
    out, A, _ = adgn_step(g, H, [[0.0, 1.0], [0.0, 0.0]],
                          step_size=1.0, gamma=0.0)
    approx(A[0][0], 0.5)
    approx(A[0][1], 0.5)
    t = math.tanh(0.5)
    approx(out[0][0], 1.0 + t)
    approx(out[0][1], -t)
    approx(out[1][0], t)
    approx(out[1][1], 1.0 - t)


def test_adgn_step_isolated_node_uses_self_only():
    # An isolated node's mix is its own state (self-loop
    # weight 1), so with the W above U = H @ K^T.
    g = Graph(1, 1)
    g.set_features(0, [2.0])
    out, A, _ = adgn_step(g, [[2.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]],
                          step_size=1.0, gamma=0.0)
    approx(A[0][0], 2.0)
    approx(out[0][0], 2.0)
    approx(out[0][1], -math.tanh(2.0))


def test_adgn_step_rejects_bad_parameters():
    g = _two_node_graph()
    for kwargs in ({"step_size": 0.0}, {"gamma": -0.1}):
        try:
            adgn_step(g, [[1.0]], [[0.0]], **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} not rejected")


def test_model_rejects_bad_parameters():
    for kwargs in ({"steps": 0}, {"hidden_dim": 0},
                   {"step_size": -1.0}, {"gamma": -0.5}):
        try:
            AntiSymmetricGNN(3, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} not rejected")


def test_step_displacement_zero_at_identity():
    m = AntiSymmetricGNN(1, hidden_dim=2, steps=3, seed=1,
                         step_size=0.5, gamma=0.0)
    m.W = [[0.0, 0.0], [0.0, 0.0]]
    g = _two_node_graph()
    assert m.step_displacement(g, 0) == [0.0, 0.0, 0.0]


def test_step_displacement_matches_update_norm():
    m = AntiSymmetricGNN(1, hidden_dim=2, steps=2, seed=1,
                         step_size=0.5, gamma=0.1)
    g = _two_node_graph()
    _, cache = m.forward(g, [0])
    for s, step in enumerate(cache["steps"]):
        y = step["Y"][0]
        expected = 0.5 * math.sqrt(sum(t * t for t in y))
        approx(m.step_displacement(g, 0)[s], expected)


def test_checkpoint_round_trip():
    m = AntiSymmetricGNN(3, hidden_dim=4, steps=2, seed=5)
    g = Graph(3, 3)
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    for v in range(3):
        g.set_features(v, [0.1 * v, 1.0, -0.5])
    before = m.predict(g, [0, 1, 2])
    m2 = AntiSymmetricGNN(3, hidden_dim=4, steps=2, seed=99)
    m2.load_state_dict(m.state_dict())
    after = m2.predict(g, [0, 1, 2])
    for v in before:
        approx(before[v], after[v], tol=1e-12)


def _numeric_grad_check():
    import random as _random

    rng = _random.Random(1)
    g = Graph(4, 3)
    for a, b in [(0, 1), (1, 2), (2, 3), (0, 2)]:
        g.add_edge(a, b)
    for v in range(4):
        g.set_features(v, [rng.uniform(-1, 1) for _ in range(3)])
        g.labels[v] = v % 2
    m = AntiSymmetricGNN(3, hidden_dim=4, steps=2, lr=0.0, seed=3)
    targets = [0, 1, 2, 3]
    labels = {v: g.labels[v] for v in targets}

    def loss_only():
        probs, _ = m.forward(g, targets)
        total = 0.0
        for v in targets:
            p = min(max(probs[v], 1e-9), 1 - 1e-9)
            total += -(labels[v] * math.log(p)
                       + (1 - labels[v]) * math.log(1 - p))
        return total / len(targets)

    m.train_batch(g, targets, labels)
    analytic = {
        "W": [row[:] for row in m.gW],
        "W1": [row[:] for row in m.gW1],
        "w_out": m.gw_out[:],
        "b_out": m.gb_out,
    }
    eps = 1e-6
    worst = 0.0
    for name, mat in (("W", m.W), ("W1", m.W1)):
        for i in range(len(mat)):
            for j in range(len(mat[i])):
                orig = mat[i][j]
                mat[i][j] = orig + eps
                lp = loss_only()
                mat[i][j] = orig - eps
                lm = loss_only()
                mat[i][j] = orig
                num = (lp - lm) / (2 * eps)
                worst = max(worst, abs(num - analytic[name][i][j]))
    for i in range(len(m.w_out)):
        orig = m.w_out[i]
        m.w_out[i] = orig + eps
        lp = loss_only()
        m.w_out[i] = orig - eps
        lm = loss_only()
        m.w_out[i] = orig
        num = (lp - lm) / (2 * eps)
        worst = max(worst, abs(num - analytic["w_out"][i]))
    orig = m.b_out
    m.b_out = orig + eps
    lp = loss_only()
    m.b_out = orig - eps
    lm = loss_only()
    m.b_out = orig
    worst = max(worst, abs((lp - lm) / (2 * eps) - analytic["b_out"]))
    for j in range(len(m.b1)):
        orig = m.b1[j]
        m.b1[j] = orig + eps
        lp = loss_only()
        m.b1[j] = orig - eps
        lm = loss_only()
        m.b1[j] = orig
        num = (lp - lm) / (2 * eps)
        worst = max(worst, abs(num - m.gb1[j]))
    return worst


def test_gradient_check_end_to_end():
    worst = _numeric_grad_check()
    assert worst < 1e-5, f"max gradient error {worst}"


def test_adgn_trains_on_dense_ring():
    gen = GraphGenerator(seed=7)
    g = gen.generate(n=200, ring_size=18)
    train_ids, val_ids = train_val_split(g.labels, seed=7)
    model, _ = train_adgn(g, train_ids, val_ids, hidden_dim=16,
                          steps=3, lr=0.5, batch_size=64,
                          epochs=100, patience=25, seed=7)
    y = [g.labels[v] for v in val_ids]
    s = [model.predict(g, [v])[v] for v in val_ids]
    auc = evaluate_all(y, s)["auc"]
    assert auc >= 0.90, f"ADGN AUC {auc}"
    # The shared W must have moved off its init for the
    # propagation to be doing anything at all.
    fresh = AntiSymmetricGNN(g.feature_dim, hidden_dim=16, steps=3, seed=7)
    moved = sum(abs(model.W[i][j] - fresh.W[i][j])
                for i in range(16) for j in range(16))
    assert moved > 0.1, f"W barely moved: {moved}"
