"""Elastic GNN vs the plain GCN and the feature-only baseline
on the same fraud-ring graph, plus the preserved-disagreement
readout for ring members and background accounts.

The elastic step smooths with the usual low-pass mix, then
soft-thresholds the disagreement channel: disagreements below
tau are treated as noise and smoothed away, larger ones
survive reduced by tau. Plain smoothing pays quadratically
for a large disagreement and averages a bridge account into
its neighbourhood; the L1 half lets it keep differing.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_elastic,
    train_gcn,
    train_mlp,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_ids, val_ids = train_val_split(g.labels, seed=7)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining Elastic GNN (2 steps, alpha 0.1, tau 0.05, 100 epochs)...")
elastic, elastic_hist = train_elastic(g, train_ids, val_ids, hidden_dim=16,
                                      steps=2, lr=0.5, batch_size=64,
                                      epochs=100, patience=25, seed=7)
print(f"  epochs run: {len(elastic_hist['train_loss'])}, "
      f"best val loss: {min(elastic_hist['val_loss']):.4f}")

print("training GCN (2-layer, normalized, 100 epochs)...")
gcn, _ = train_gcn(g, train_ids, val_ids, hidden_dim=16, lr=0.5,
                   batch_size=64, epochs=100, patience=25, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "Elastic GNN (L2 smooth + L1 shrink)": [elastic.predict(g, [v])[v] for v in val_ids],
    "GCN (2-layer, normalized)": [gcn.predict(g, [v])[v] for v in val_ids],
    "MLP (features only)": mlp.predict([g.features[v] for v in val_ids]),
}

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<34}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, s in scores.items():
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<34}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")

print("\nmean preserved-disagreement fraction by group:")
for step in range(elastic.steps):
    for label, group in (("ring", [v for v in val_ids if v in ring]),
                         ("background", [v for v in val_ids if v not in ring])):
        if not group:
            continue
        mean_frac = (sum(elastic.preserved_disagreement(g, v)[step]
                         for v in group) / len(group))
        print(f"  step {step} {label:<11} {mean_frac:.3f}")

print("\nRead the preserved fractions against the metrics: the "
      "fraction says how much of each group's disagreement the "
      "L1 term judged structural rather than noise. tau is a "
      "single global threshold on the hidden scale, so treat "
      "the split as the mechanism's own account of itself, not "
      "as a label.")
