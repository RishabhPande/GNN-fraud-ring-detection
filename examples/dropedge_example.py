"""DropEdge GCN vs the plain GCN on the same fraud-ring graph,
plus the deployment question DropEdge is for: what happens to
each model when the graph it is scored on is missing edges?

Protocol: the GCN family's split (val_frac 0.25) and schedule
(100 epochs, patience 25, lr 0.5). DropEdge trains on a fresh
kept-edge mask every epoch (keep_prob 0.8) and, like the plain
GCN, scores on the full graph. The robustness check then deletes
30% of the edges from the *scoring* graph (one fixed sample,
seed 99) and re-scores both already-trained models on it: no
retraining, no threshold refit beyond each model's own F1 tune
on the damaged graph, so the comparison is purely how much
ranking each training regime loses when the wiring is incomplete.
"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    Graph,
    GraphGenerator,
    all_edges,
    best_threshold_f1,
    evaluate_all,
    sample_keep_mask,
    train_dropedge,
    train_gcn,
    train_mlp,
    train_val_split,
)


def damaged_copy(g, keep):
    """A copy of g keeping only the edges in ``keep`` (features
    and labels carried over)."""
    out = Graph(g.n, g.feature_dim)
    for u, v in sorted(keep):
        out.add_edge(u, v)
    out.features = [list(x) for x in g.features]
    out.labels = list(g.labels)
    return out


gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_ids, val_ids = train_val_split(g.labels, val_frac=0.25, seed=7)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining DropEdge GCN (keep_prob 0.8, fresh mask per epoch)...")
de, de_hist = train_dropedge(g, train_ids, val_ids, hidden_dim=16,
                             keep_prob=0.8, lr=0.5, batch_size=64,
                             epochs=100, patience=25, seed=7)
print(f"  epochs run: {len(de_hist['train_loss'])}, "
      f"best val loss: {min(de_hist['val_loss']):.4f}")

print("training plain GCN (same schedule, full graph every epoch)...")
gcn, _ = train_gcn(g, train_ids, val_ids, hidden_dim=16,
                   lr=0.5, batch_size=64, epochs=100, patience=25, seed=7)

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

keep70 = sample_keep_mask(g, 0.7, random.Random(99))
g_dmg = damaged_copy(g, keep70)
print(f"\ndamaged scoring graph: kept {len(keep70)} of "
      f"{g.edge_count()} edges (30% deleted, seed 99)")

rows = [
    ("DropEdge GCN (keep 0.8)", de, g),
    ("DropEdge GCN (keep 0.8)", de, g_dmg),
    ("GCN (2-layer, normalized)", gcn, g),
    ("GCN (2-layer, normalized)", gcn, g_dmg),
]
print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<28}{'graph':<10}{'thr':>6}{'precision':>10}"
      f"{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, model, gg in rows:
    s = [model.predict(gg, [v])[v] for v in val_ids]
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    tag = "full" if gg is g else "damaged"
    print(f"  {name:<28}{tag:<10}{thr:>6.2f}{m['precision']:>10.3f}"
          f"{m['recall']:>8.3f}{m['f1']:>8.3f}{auc:>8.3f}")
s_mlp = mlp.predict([g.features[v] for v in val_ids])
thr, m = best_threshold_f1(y_true, s_mlp)
auc = evaluate_all(y_true, s_mlp)["auc"]
print(f"  {'MLP (features only)':<28}{'full':<10}{thr:>6.2f}"
      f"{m['precision']:>10.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{auc:>8.3f}")

print(f"\nall_edges check: {len(all_edges(g))} undirected edges; "
      "DropEdge with keep_prob 1.0 is exactly the plain GCN "
      "(pinned bit-for-bit in the tests).")
