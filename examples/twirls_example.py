"""TWIRLS-style energy propagation vs the plain GCN and the
feature-only baseline on the same fraud-ring graph, plus a
step-count sweep.

TWIRLS does not pick a filter directly. It picks an energy,
fidelity to the encoded state plus a Dirichlet penalty on
disagreement across edges, and runs gradient descent on it:
each step pulls a node back toward its own features and
toward its neighbours at a fixed rate. The schedule is the
longer, hotter one (150 epochs, patience 40, lr 1.0): at
the GCN family's schedule the model underfits badly.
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
    train_twirls,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_ids, val_ids = train_val_split(g.labels, seed=7)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining TWIRLS (energy descent, steps=6, step 0.5, lam 1.0)...")
twirls, hist = train_twirls(g, train_ids, val_ids, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")

print("training GCN (2-layer, normalised, its own schedule)...")
gcn, _ = train_gcn(g, train_ids, val_ids, hidden_dim=16, lr=0.5,
                   batch_size=64, epochs=100, patience=25, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "TWIRLS (energy descent, steps=6)": [twirls.predict(g, [v])[v] for v in val_ids],
    "GCN (2-layer, normalised)": [gcn.predict(g, [v])[v] for v in val_ids],
    "MLP (features only)": mlp.predict([g.features[v] for v in val_ids]),
}

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<34}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, s in scores.items():
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<34}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")

print("\nstep-count sweep (same schedule, only steps changes):")
print(f"  {'steps':>6}{'AUC':>8}{'F1':>8}")
for steps in (0, 1, 3, 6):
    if steps == 6:
        s = scores["TWIRLS (energy descent, steps=6)"]
    else:
        m_k, _ = train_twirls(g, train_ids, val_ids, steps=steps, seed=7)
        s = [m_k.predict(g, [v])[v] for v in val_ids]
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {steps:>6}{auc:>8.3f}{m['f1']:>8.3f}")

print("\nThe energy view is honest about its trade: the "
      "fidelity term that keeps a node near its own features "
      "also resists the neighbourhood pull that finds the "
      "ring, so depth helps only up to the point where the "
      "descent nears its fixed point, and the model still "
      "lands just under the plain GCN here.")
