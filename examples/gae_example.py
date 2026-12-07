"""Graph Autoencoder link prediction on the fraud-ring graph.

Hide 20% of the edges, train the autoencoder on the rest, and
ask it to rank the hidden links against random non-edges. The
encoder never sees the hidden edges (link_split removes them
from the training graph), so a high AUC is a real prediction,
not the model reading the answer off the wiring. The breakdown
at the end asks the investigative question: of the hidden links,
how well does it rank the ring-internal ones, the links an
investigator would most want flagged before they are observed?
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    link_split,
    sample_negative_edges,
    train_gae,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
ring = set(gen.ring_nodes(g))
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(ring)} planted ring members")

train_g, train_pos, val_pos = link_split(g, val_frac=0.2, seed=7)
print(f"link split: {len(train_pos)} training edges, "
      f"{len(val_pos)} held-out edges hidden from the encoder")

print("\ntraining Graph Autoencoder (GCN encoder, dot-product decoder)...")
model, hist = train_gae(train_g, train_pos, val_pos, hidden_dim=16,
                        emb_dim=16, lr=0.5, epochs=100, patience=25,
                        seed=7, held_out=val_pos)
print(f"  epochs run: {len(hist['train_loss'])}, "
      f"best val loss: {min(hist['val_loss']):.4f}")

val_neg = sample_negative_edges(train_g, len(val_pos), seed=123,
                                exclude=set(val_pos))
pairs = list(val_pos) + val_neg
y_true = [1] * len(val_pos) + [0] * len(val_neg)
scores = model.predict_links(train_g, pairs)
thr, m = best_threshold_f1(y_true, scores)
auc = evaluate_all(y_true, scores)["auc"]
print("\nheld-out link prediction (hidden edges vs random non-edges):")
print(f"  {'model':<38}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
print(f"  {'Graph Autoencoder (link prediction)':<38}{thr:>6.2f}"
      f"{m['precision']:>10.3f}{m['recall']:>8.3f}{m['f1']:>8.3f}{auc:>8.3f}")
print(f"  {'random ranking (reference)':<38}{'':>6}{'':>10}{'':>8}{'':>8}{0.500:>8.3f}")

ring_val = [p for p in val_pos if p[0] in ring and p[1] in ring]
if ring_val:
    ring_neg = val_neg[:len(ring_val)]
    rpairs = ring_val + ring_neg
    ry = [1] * len(ring_val) + [0] * len(ring_neg)
    rscores = model.predict_links(train_g, rpairs)
    rauc = evaluate_all(ry, rscores)["auc"]
    print(f"\nheld-out ring-internal links: {len(ring_val)} hidden, "
          f"AUC {rauc:.3f} against the same number of random non-edges")

print("\nThe decoder has no parameters of its own: a hidden link scores "
      "high exactly when the encoder places its endpoints in the same "
      "direction, so the ranking is a readout of the pocket structure "
      "the wiring alone creates.")
