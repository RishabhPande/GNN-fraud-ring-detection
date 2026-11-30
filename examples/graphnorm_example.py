"""GraphNorm GCN vs the plain GCN on the same fraud-ring
graph, plus a look at the learned alpha values.

GraphNorm standardizes each embedding dimension across the
graph, but with a learnable alpha controlling how much of
the graph mean is subtracted first: alpha 1 is full
centering, alpha 0 keeps the mean. The example prints the
trained alphas so the reader can see whether this graph
wants its mean removed or kept.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_gcn,
    train_graphnorm,
    train_mlp,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_ids, val_ids = train_val_split(g.labels, val_frac=0.25, seed=7)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining GraphNorm GCN (2-layer, lr 0.5)...")
gn, gn_hist = train_graphnorm(g, train_ids, val_ids, hidden_dim=16,
                              lr=0.5, batch_size=64, epochs=100,
                              patience=25, seed=7)
print(f"  epochs run: {len(gn_hist['train_loss'])}, "
      f"best val loss: {min(gn_hist['val_loss']):.4f}")

print("training plain GCN (2-layer, same schedule)...")
gcn, _ = train_gcn(g, train_ids, val_ids, hidden_dim=16, lr=0.5,
                   batch_size=64, epochs=100, patience=25, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "GraphNorm GCN (2-layer)": [gn.predict(g, [v])[v] for v in val_ids],
    "GCN (2-layer, normalized)": [gcn.predict(g, [v])[v] for v in val_ids],
    "MLP (features only)": mlp.predict([g.features[v] for v in val_ids]),
}

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<32}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, s in scores.items():
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")

print("\nlearned GraphNorm alpha per layer (init 1.0 = full centering):")
for i, norm in enumerate(gn.norms):
    vals = ", ".join(f"{a:.3f}" for a in norm.alpha)
    print(f"  layer {i + 1}: mean {sum(norm.alpha)/len(norm.alpha):.3f}  [{vals}]")

print("\nAlpha is the honest part: values that stay near 1 say the "
      "graph mean was noise for those dimensions, values that drift "
      "toward 0 say the mean itself carried signal worth keeping.")
