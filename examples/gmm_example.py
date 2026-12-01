"""MoNet / GMMConv vs the plain GCN and GraphSAGE on the
same fraud-ring graph, plus a look at the learned Gaussian
kernels.

MoNet weights each neighbour by a mixture of Gaussian kernels
over degree pseudo-coordinates [1/sqrt(deg(v)+1),
1/sqrt(deg(u)+1)]: each kernel is a soft region of degree
space with its own message transform, so one kernel can
listen to hub-to-hub messages and another to messages from
low-degree background accounts. The example prints the
trained first-layer centres and widths so the reader can see
which regions the model actually used.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_gcn,
    train_gmm,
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

print("\ntraining MoNet / GMMConv (2-layer, 4 kernels, lr 0.5)...")
gmm, gmm_hist = train_gmm(g, train_ids, val_ids, hidden_dim=16,
                          n_kernels=4, lr=0.5, batch_size=64,
                          epochs=100, patience=25, seed=7)
print(f"  epochs run: {len(gmm_hist['train_loss'])}, "
      f"best val loss: {min(gmm_hist['val_loss']):.4f}")

print("training plain GCN (2-layer, same schedule)...")
gcn, _ = train_gcn(g, train_ids, val_ids, hidden_dim=16, lr=0.5,
                   batch_size=64, epochs=100, patience=25, seed=7)

print("training GraphSAGE (2-layer, mean agg)...")
sage, _ = train_sage(g, train_ids, val_ids, hidden_dim=16, lr=0.1,
                     batch_size=32, epochs=60, patience=12, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

scores = {
    "MoNet / GMMConv (2-layer)": [gmm.predict(g, [v])[v] for v in val_ids],
    "GCN (2-layer, normalized)": [gcn.predict(g, [v])[v] for v in val_ids],
    "GraphSAGE (2-layer, mean agg)": [sage.predict(g, [v])[v] for v in val_ids],
    "MLP (features only)": mlp.predict([g.features[v] for v in val_ids]),
}

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<32}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, s in scores.items():
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")

print("\nlearned first-layer Gaussian kernels (init centres on the "
      "0.25/0.55/0.85 grid, width 0.300):")
import math

for k in range(gmm.layer1.n_kernels):
    mu = gmm.layer1.mu[k]
    sigma = [math.exp(s) for s in gmm.layer1.log_sigma[k]]
    print(f"  kernel {k}: centre ({mu[0]:.3f}, {mu[1]:.3f})  "
          f"width ({sigma[0]:.3f}, {sigma[1]:.3f})")

print("\nThe centres are the honest part: a centre that drifts "
      "toward small coordinates is listening to hub pairs (small "
      "1/sqrt(deg+1) means large degree), and a width that grows "
      "says that region of degree space was not worth separating.")
