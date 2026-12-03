"""GatedGCN vs GraphConv and GraphSAGE on the same fraud-ring graph.

GatedGCN (Bresson and Laurent) gives every directed edge a scalar
sigmoid gate read off the pair of endpoint states, and scales the
neighbour message by it. Unlike GAT's softmax the gates do not
compete: a node can take every counterparty at full weight or shut
the wiring off entirely. The question is whether per-edge gating
buys anything over GraphConv's plain count-preserving sum on a
ring whose members are camouflaged to look alike pairwise.
"""

import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_gated,
    train_gconv,
    train_sage,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_ids, val_ids = train_val_split(g.labels, seed=7)
y_true = [g.labels[v] for v in val_ids]

print("\ntraining GatedGCN (2-layer, sigmoid edge gates)...")
model, hist = train_gated(g, train_ids, val_ids, hidden_dim=16,
                          lr=0.1, batch_size=64, epochs=60,
                          patience=12, seed=7)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")
print(f"  learned gate biases: layer 1 {model.layer1.b_gate:.3f}, "
      f"layer 2 {model.layer2.b_gate:.3f} (0.0 at init)")

ring_gates, other_gates = [], []
for v in range(g.n):
    for u, eta in model.gate_weights(g, v).items():
        if v in ring and u in ring:
            ring_gates.append(eta)
        else:
            other_gates.append(eta)
print(f"  first-layer gates: ring-to-ring mean "
      f"{statistics.mean(ring_gates):.3f}, all other edges mean "
      f"{statistics.mean(other_gates):.3f}")

print("training GraphConv (2-layer, sum)...")
gconv, _ = train_gconv(g, train_ids, val_ids, hidden_dim=16,
                       lr=0.1, batch_size=64, epochs=60,
                       patience=12, seed=7)

print("training GraphSAGE (2-layer, mean agg)...")
sage, _ = train_sage(g, train_ids, val_ids, hidden_dim=16,
                     k1=5, k2=5, lr=0.1, batch_size=64,
                     epochs=60, patience=12, seed=7)

scores = {
    "GatedGCN (2-layer, gated sum)": [model.predict(g, [v])[v]
                                      for v in val_ids],
    "GraphConv (2-layer, sum)": [gconv.predict(g, [v])[v] for v in val_ids],
    "GraphSAGE (2-layer, mean agg)": [sage.predict(g, [v])[v]
                                      for v in val_ids],
}

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<32}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, s in scores.items():
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")
