"""ADGN (anti-symmetric propagation) vs the plain GCN and the
feature-only baseline on the same fraud-ring graph, plus the
step-displacement readout for ring members and background
accounts.

Every other propagation in this repo is dissipative: each step
mixes a node toward its neighbours, so depth costs signal.
ADGN propagates with the anti-symmetric part of one shared
matrix, K = W - W^T, inside an Euler step with a tanh: the
linear part rotates state instead of shrinking it, so in
principle the steps can run longer without the states
collapsing into each other. The displacement readout is the
empirical check: how far each step actually moves a node.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_adgn,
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

print("\ntraining ADGN (3 steps, step_size 0.5, gamma 0.1, 100 epochs)...")
adgn, adgn_hist = train_adgn(g, train_ids, val_ids, hidden_dim=16,
                             steps=3, lr=0.5, batch_size=64,
                             epochs=100, patience=25, seed=7)
print(f"  epochs run: {len(adgn_hist['train_loss'])}, "
      f"best val loss: {min(adgn_hist['val_loss']):.4f}")

print("training GCN (2-layer, normalized, 100 epochs)...")
gcn, _ = train_gcn(g, train_ids, val_ids, hidden_dim=16, lr=0.5,
                   batch_size=64, epochs=100, patience=25, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "ADGN (anti-symmetric prop)": [adgn.predict(g, [v])[v] for v in val_ids],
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

print("\nmean step displacement by group:")
for step in range(adgn.steps):
    for label, group in (("ring", [v for v in val_ids if v in ring]),
                         ("background", [v for v in val_ids if v not in ring])):
        if not group:
            continue
        mean_d = (sum(adgn.step_displacement(g, v)[step]
                      for v in group) / len(group))
        print(f"  step {step} {label:<11} {mean_d:.3f}")

print("\nRead the displacement against the metrics: a dissipative "
      "mix moves nodes less and less as their states converge, so "
      "displacement that holds up across steps is the rotation "
      "doing its job, and displacement that decays to zero means "
      "the anti-symmetry bought nothing on this graph. The tanh "
      "and the finite step size bend the continuous guarantee, "
      "so the readout, not the theorem, is the evidence here.")
