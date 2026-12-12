"""FeaStNet vs GraphSAGE mean and the feature-only baseline.

FeaSt (Verma et al.) routes every neighbour's state through
one of M kernel matrices, the routing decided per pair by a
softmax over a learned linear map of the two endpoints'
concatenated states. The routing reads *pairs of profiles*,
and this generator camouflages profiles, so whether the
assignments learn to separate ring pairs from background pairs
- or stay near the uniform 1 / M start while the sum
aggregation underneath does the ranking - is the result, not
just the headline score.
"""

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_feast,
    train_mlp,
    train_sage,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_ids, val_ids = train_val_split(g.labels, val_frac=0.25, seed=7)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining FeaStNet (2-layer, 3 kernels per layer)...")
model, hist = train_feast(g, train_ids, val_ids, hidden_dim=16,
                          num_kernels=3, lr=0.1, batch_size=64,
                          epochs=60, patience=12, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")
ma = model.mean_assignment(g, g.features, layer=1)
print(f"  mean first-layer assignment: {[round(x, 3) for x in ma]} "
      f"(uniform start: {1.0 / model.num_kernels:.3f} each)")

print("training GraphSAGE (2-layer, mean agg)...")
sage, _ = train_sage(g, train_ids, val_ids, hidden_dim=16,
                     k1=5, k2=5, lr=0.1, batch_size=64,
                     epochs=60, patience=12, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "FeaStNet (feature-steered)": [model.predict(g, [v])[v]
                                   for v in val_ids],
    "GraphSAGE (2-layer, mean agg)": [sage.predict(g, [v])[v]
                                      for v in val_ids],
    "MLP (features only)": mlp.predict([g.features[v] for v in val_ids]),
}

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<32}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, s in scores.items():
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")

# Does the routing separate? Mean assignment and mean top-kernel
# share for pairs whose target is a ring member, against pairs
# whose target is a background account (first layer, raw
# features). Uniform routing would give both groups the same
# assignment and a top share of exactly 1 / M.
layer = model.layer1
groups = {"ring targets": ([], []), "background targets": ([], [])}
for v in range(g.n):
    key = "ring targets" if v in ring else "background targets"
    sums, tops = groups[key]
    for u in [v] + g.neighbors(v):
        q = layer.assignments(g.features, v, u)
        if not sums:
            sums.extend([0.0] * len(q))
        for m in range(len(q)):
            sums[m] += q[m]
        tops.append(max(q))
for key, (sums, tops) in groups.items():
    n_pairs = len(tops)
    mean_q = [round(s / n_pairs, 3) for s in sums]
    print(f"\n{key}: {n_pairs} pairs, mean assignment {mean_q}, "
          f"mean top-kernel share {sum(tops) / n_pairs:.3f} "
          f"(uniform: {1.0 / model.num_kernels:.3f})")

norms = []
for m in range(model.num_kernels):
    Wm = model.layer1.W[m]
    norms.append(math.sqrt(sum(x * x for row in Wm for x in row)))
print(f"\nfirst-layer kernel Frobenius norms: "
      f"{[round(x, 3) for x in norms]}")
print("\nThe assignment is a routing, not a gate: every kernel's "
      "share is positive for every pair, so separation, if it "
      "comes, is a matter of degree - read it off the two groups "
      "above, not off the headline.")
