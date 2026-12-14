"""Negative-binomial diffusion on the seed-7 dense ring.

NB diffusion (gnn_fraud/nb.py) is the fourth one-parameter
shape in the repo's diffusion family: propagation powers
weighted by a negative-binomial distribution over hop counts
(shape r = 2), the truncated tail mass on the last term, and
the success probability p as the only learned filter
parameter. Against the geometric (PPR) at the same per-hop
decay, its (k + 1) polynomial prefactor shifts mass toward
longer hops. The comparison below is the PPR diffusion on
the same split: same encoder shape, same head, both filters
learn exactly one number.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    nb_coeffs,
    train_mlp,
    train_nb,
    train_ppr,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(gen.ring_nodes(g))} planted ring members")

train_ids, val_ids = train_val_split(g.labels, seed=7, val_frac=0.25)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining NB diffusion (K=10, r=2, p init 0.4)...")
model, hist = train_nb(g, train_ids, val_ids, hidden_dim=16,
                       K=10, lr=0.5, batch_size=64, epochs=100,
                       patience=25, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")
p = model.success_probability()
coeffs = nb_coeffs(p, model.K, model.r)
print(f"  learned p: {p:.3f} (init 0.400), untruncated mean hops "
      f"{model.mean_hops():.2f} (init 3.00)")
print(f"  coefficients: theta_0 {coeffs[0]:.3f}, theta_1 {coeffs[1]:.3f}, "
      f"theta_5 {coeffs[5]:.3f}, tail theta_10 {coeffs[10]:.3f}")

print("\ntraining PPR diffusion (learned alpha) on the same split...")
ppr, phist = train_ppr(g, train_ids, val_ids, hidden_dim=16,
                       K=10, lr=0.5, batch_size=64, epochs=100,
                       patience=25, seed=7)
print(f"  epochs run: {len(phist['train_loss'])}, "
      f"best val loss: {min(phist['val_loss']):.4f}")

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<32}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, m in (("NB diffusion (learned p)", model),
                ("PPR diffusion (learned alpha)", ppr)):
    s = [m.predict(g, [v])[v] for v in val_ids]
    thr, met = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{met['precision']:>10.3f}{met['recall']:>8.3f}"
          f"{met['f1']:>8.3f}{auc:>8.3f}")
s = mlp.predict([g.features[v] for v in val_ids])
thr, met = best_threshold_f1(y_true, s)
print(f"  {'MLP (features only)':<32}{thr:>6.2f}{met['precision']:>10.3f}"
      f"{met['recall']:>8.3f}{met['f1']:>8.3f}"
      f"{evaluate_all(y_true, s)['auc']:>8.3f}")
print("\nOne seed only, and NB diffusion is not yet in the seed sweep.")
