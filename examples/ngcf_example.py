"""NGCF vs the plain GCN vs the feature-only baseline on the
same fraud-ring graph, plus a post-hoc interaction ablation.

NGCF is the one propagation design here whose message depends
on the pair, not just the neighbour: alongside W1 @ h_u it adds
W2 @ (h_v * h_u), an elementwise interaction between the
target's and the neighbour's states. The ablation below zeroes
the trained model's interaction matrices and re-scores without
retraining, which says how much of the ranking the trained
interaction term itself carries on this graph.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_gcn,
    train_mlp,
    train_ngcf,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_ids, val_ids = train_val_split(g.labels, seed=7)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining NGCF (encoder + 2 interaction layers)...")
ngcf, ngcf_hist = train_ngcf(g, train_ids, val_ids, hidden_dim=16,
                             lr=0.5, batch_size=64,
                             epochs=100, patience=25, seed=7)
print(f"  epochs run: {len(ngcf_hist['train_loss'])}, "
      f"best val loss: {min(ngcf_hist['val_loss']):.4f}")

print("training GCN (2-layer, normalized, same schedule)...")
gcn, _ = train_gcn(g, train_ids, val_ids, hidden_dim=16, lr=0.5,
                   batch_size=64, epochs=100, patience=25, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "NGCF (interaction prop)": [ngcf.predict(g, [v])[v] for v in val_ids],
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

# Post-hoc ablation: zero the interaction matrices of the
# trained model and re-score. The additive path was trained
# alongside the interaction, so this understates a from-scratch
# additive model - it measures what the trained W2 carries.
saved_W2 = [[list(row) for row in layer.W2] for layer in ngcf.layers]
for layer in ngcf.layers:
    layer.W2 = [[0.0] * layer.dim for _ in range(layer.dim)]
abl = [ngcf.predict(g, [v])[v] for v in val_ids]
thr, m = best_threshold_f1(y_true, abl)
print(f"\nNGCF with trained W2 zeroed:      AUC "
      f"{evaluate_all(y_true, abl)['auc']:.3f}, F1 {m['f1']:.3f} "
      f"(post-hoc ablation, no retraining)")
for layer, saved in zip(ngcf.layers, saved_W2):
    layer.W2 = saved

w2_norms = []
for layer in ngcf.layers:
    w2_norms.append(sum(x * x for row in layer.W2 for x in row) ** 0.5)
print(f"trained W2 Frobenius norms: layer 1 {w2_norms[0]:.3f}, "
      f"layer 2 {w2_norms[1]:.3f}")

print("\nThe interaction term is a pairwise signal: a dimension "
      "fires only where both endpoints are active in it, which "
      "the additive layers in this repo cannot express.")
