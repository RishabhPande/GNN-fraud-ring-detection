"""Seventh-root diffusion on the seed-7 dense ring.

Seventh-root diffusion (gnn_fraud/seventhroot.py) is the
heaviest-tailed power shape in the repo's diffusion family:
propagation powers weighted by (1 + s k) ** (-1/7) normalized
over k = 0..K, with the scale s as the only learned filter
parameter, trained in log space from 1.0. Because the tail
falls as k ** (-1/7), it falls slower than the sixth
root's k ** (-1/6) and far slower than any exponential.
Only the logarithmic shape falls slower, and it is not a
power at all. The comparison below is the Sixth-root
diffusion on the same split: same encoder shape, same head,
both filters learn exactly one number.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    seventhroot_coeffs,
    evaluate_all,
    train_seventhroot,
    train_mlp,
    train_sixthroot,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(gen.ring_nodes(g))} planted ring members")

train_ids, val_ids = train_val_split(g.labels, seed=7, val_frac=0.25)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining Seventh-root diffusion (K=10, s init 1.0)...")
model, hist = train_seventhroot(g, train_ids, val_ids, hidden_dim=16,
                           K=10, lr=0.5, batch_size=64, epochs=100,
                           patience=25, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")
s = model.scale()
coeffs = seventhroot_coeffs(s, model.K)
print(f"  learned s: {s:.3f} (init 1.000), mean hops "
      f"{model.mean_hops():.2f}")
print(f"  coefficients: theta_0 {coeffs[0]:.3f}, theta_1 {coeffs[1]:.3f}, "
      f"theta_5 {coeffs[5]:.3f}, theta_10 {coeffs[10]:.3f}")

print("\ntraining Sixth-root diffusion (learned s) on the same split...")
pl, phist = train_sixthroot(g, train_ids, val_ids, hidden_dim=16,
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
for name, m in (("SeventhRoot diffusion (learned s)", model),
                ("Sixth-root diffusion (learned s)", pl)):
    sc = [m.predict(g, [v])[v] for v in val_ids]
    thr, met = best_threshold_f1(y_true, sc)
    auc = evaluate_all(y_true, sc)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{met['precision']:>10.3f}{met['recall']:>8.3f}"
          f"{met['f1']:>8.3f}{auc:>8.3f}")
sc = mlp.predict([g.features[v] for v in val_ids])
thr, met = best_threshold_f1(y_true, sc)
print(f"  {'MLP (features only)':<32}{thr:>6.2f}{met['precision']:>10.3f}"
      f"{met['recall']:>8.3f}{met['f1']:>8.3f}"
      f"{evaluate_all(y_true, sc)['auc']:>8.3f}")
print("\nOne seed only, and Seventh-root diffusion is not yet in the seed sweep.")
