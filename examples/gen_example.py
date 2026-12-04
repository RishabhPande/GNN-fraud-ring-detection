"""GENConv vs GraphSAGE mean and the feature-only baseline on
the same fraud-ring graph, plus the learned temperatures.

GENConv (Li et al., DeeperGCN) aggregates with a per-dimension
softmax over the neighbor states, temperature beta learned per
layer: beta = 0 is exactly the mean, a large beta approaches
the per-dimension max. On this generator mean is the fragile
aggregator and max is the perfect one, so where the two betas
land, and how concentrated the trained weights are, is the
result - not just the headline score.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    softmax_weights,
    train_gen,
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

print("\ntraining GENConv (2-layer, softmax agg, beta init 1.0)...")
model, hist = train_gen(g, train_ids, val_ids, hidden_dim=16,
                        beta_init=1.0, lr=0.1, batch_size=64,
                        epochs=60, patience=12, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")
b1, b2 = model.betas()
print(f"  learned betas: layer 1 {b1:.3f}, layer 2 {b2:.3f} "
      f"(init 1.0; 0 = mean, large = per-dimension max)")

print("training GraphSAGE (2-layer, mean agg)...")
sage, _ = train_sage(g, train_ids, val_ids, hidden_dim=16,
                     k1=5, k2=5, lr=0.1, batch_size=64,
                     epochs=60, patience=12, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "GENConv (2-layer, softmax agg)": [model.predict(g, [v])[v]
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

# How concentrated is the trained first layer's listening? For
# each ring member, the mean over dimensions of the largest
# neighbor weight, against the uniform 1 / degree a mean would
# give every neighbor.
h1_input = g.features
tops, uniforms = [], []
for v in sorted(ring):
    neigh, weights = softmax_weights(g, h1_input, model.layer1.beta, v)
    if not neigh:
        continue
    width = len(weights[0])
    tops.append(sum(max(weights[i][j] for i in range(len(neigh)))
                    for j in range(width)) / width)
    uniforms.append(1.0 / len(neigh))
print(f"\nfirst-layer weight concentration on ring members: "
      f"mean top-neighbor weight {sum(tops) / len(tops):.3f} "
      f"vs uniform {sum(uniforms) / len(uniforms):.3f}")

print("\nThe softmax family contains the mean at beta = 0 and "
      "approaches the max as beta grows: the learned betas say "
      "where on that axis this graph wants its aggregation.")
