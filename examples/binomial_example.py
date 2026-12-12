"""Binomial diffusion vs the other diffusions and the baseline.

Binomial diffusion propagates hidden states with weights
C(K, k) p^k (1 - p)^(K - k) that sum to 1 and average K p hops,
which is also K rounds of lazy smoothing ((1 - p) I + p S)^K.
The smoothing probability p is learned in logit space
(init 0.5).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    binomial_coeffs,
    evaluate_all,
    train_binomial,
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

print("\ntraining binomial diffusion (learned p, K=10)...")
model, hist = train_binomial(g, train_ids, val_ids, hidden_dim=16, K=10,
                             lr=0.5, batch_size=64, epochs=100, patience=25, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")
p = model.smoothing_probability()
coeffs = binomial_coeffs(p, model.K)
print(f"  learned smoothing probability p: {p:.4f} (init 0.5)")
print(f"  coefficients: {[round(c, 4) for c in coeffs]}")
print(f"  coefficient mass: {sum(coeffs):.4f}, mean hops: {model.K * p:.2f}")

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "Binomial diffusion (learned p)": [model.predict(g, [v])[v] for v in val_ids],
    "MLP (features only)": mlp.predict([g.features[v] for v in val_ids]),
}
print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<32}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, s in scores.items():
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")
