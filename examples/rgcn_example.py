"""R-GCN example: basis-decomposed relational convolution over
accounts, devices, and merchants vs an MLP on account features alone.

Same hetero protocol as hetero_example.py. The R-GCN differs from the
relational GraphSAGE in two ways: full per-relation-normalised
neighbourhoods (no sampling), and relation matrices built as learned
combinations of two shared bases per neighbour type, so relations
share statistical strength instead of each owning a full matrix."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    HeteroGenerator, best_threshold_f1, evaluate_all, relation_matrix,
    train_mlp, train_rgcn, train_val_split, TRANSFERS, USED_BY,
)

gen = HeteroGenerator(seed=7)
g = gen.generate(n_accounts=200, ring_size=18)
counts = g.type_counts()
print(f"generated {counts[0]} accounts, {counts[1]} devices, "
      f"{counts[2]} merchants; {len(gen.ring_nodes(g))} planted ring members")

accounts = g.account_ids()
labels = [g.labels[v] for v in accounts]
tr, va = train_val_split(labels, val_frac=0.25, seed=7)
train_ids = [accounts[i] for i in tr]
val_ids = [accounts[i] for i in va]

print("\ntraining R-GCN (basis decomposition, num_bases=2)...")
model, hist = train_rgcn(g, train_ids, val_ids, hidden_dim=16,
                         num_bases=2, lr=0.1, batch_size=64,
                         epochs=60, patience=12, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")
print(f"  layer-1 coefficients: TRANSFERS "
      f"{[round(c, 3) for c in model.layer1.coeff[TRANSFERS]]}, "
      f"USED_BY {[round(c, 3) for c in model.layer1.coeff[USED_BY]]}")

print("training MLP baseline (account features only)...")
mlp, mlp_hist = train_mlp([g.features[v] for v in accounts], labels, tr, va,
                          hidden_dim=16, lr=0.3, batch_size=32,
                          epochs=150, patience=20, seed=7)
print(f"  epochs run: {len(mlp_hist['train_loss'])}, "
      f"best val loss: {min(mlp_hist['val_loss']):.4f}")

y_true = [g.labels[v] for v in val_ids]
rgcn_scores = [model.predict(g, [v])[v] for v in val_ids]
mlp_scores = mlp.predict([g.features[v] for v in val_ids])

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<34}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, scores in [("R-GCN (basis-decomposed)", rgcn_scores),
                     ("MLP (account features only)", mlp_scores)]:
    thr, m = best_threshold_f1(y_true, scores)
    auc = evaluate_all(y_true, scores)["auc"]
    print(f"  {name:<34}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")
