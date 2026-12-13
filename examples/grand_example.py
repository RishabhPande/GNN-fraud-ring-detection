"""GRAND vs the same averaged propagation trained without
DropNode, plus both scored with profiles deleted.

GRAND (Feng et al.) trains on DropNode samples: each batch,
every account's profile is independently zeroed with
probability drop_rate (survivors scaled up), and the averaged
propagation has to refill the missing accounts from their
neighbours. The control below is the identical architecture
and schedule at drop_rate 0 - which is also, at inference,
exactly the S2GC filter shape - so the only difference is the
augmentation. The second half deletes 30 percent of the
validation accounts' profiles outright (seeded, same accounts
for both models) and re-scores: that is the condition GRAND
trains for and the control never sees.
"""

import copy
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_fraud import (
    GraphGenerator,
    best_threshold_f1,
    evaluate_all,
    train_grand,
    train_mlp,
    train_val_split,
)

gen = GraphGenerator(seed=7)
g = gen.generate(n=200, ring_size=18)
print(f"generated {g.n} accounts, {g.edge_count()} edges, "
      f"{len(gen.ring_nodes(g))} planted ring members")

train_ids, val_ids = train_val_split(g.labels, seed=7)
y_true = [g.labels[v] for v in val_ids]

models = {}
for name, rate in (("GRAND (DropNode 0.5)", 0.5),
                   ("Averaged prop (no drop)", 0.0)):
    print(f"\ntraining {name} (K=5 averaged propagation)...")
    model, hist = train_grand(g, train_ids, val_ids, hidden_dim=16,
                              K=5, lr=0.5, drop_rate=rate,
                              batch_size=64, epochs=100, patience=25,
                              seed=7)
    print(f"  epochs run: {len(hist['train_loss'])}, "
          f"best val loss: {min(hist['val_loss']):.4f}")
    models[name] = model

print("training MLP baseline (node features only)...")
mlp, _ = train_mlp(g.features, g.labels, train_ids, val_ids,
                   hidden_dim=16, lr=0.3, batch_size=32,
                   epochs=150, patience=20, seed=7)

print("\nvalidation metrics (per-model F1-tuned threshold):")
print(f"  {'model':<32}{'thr':>6}{'precision':>10}{'recall':>8}{'F1':>8}{'AUC':>8}")
for name, model in models.items():
    s = [model.predict(g, [v])[v] for v in val_ids]
    thr, m = best_threshold_f1(y_true, s)
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32}{thr:>6.2f}{m['precision']:>10.3f}{m['recall']:>8.3f}"
          f"{m['f1']:>8.3f}{auc:>8.3f}")
s = mlp.predict([g.features[v] for v in val_ids])
thr, m = best_threshold_f1(y_true, s)
print(f"  {'MLP (features only)':<32}{thr:>6.2f}{m['precision']:>10.3f}"
      f"{m['recall']:>8.3f}{m['f1']:>8.3f}"
      f"{evaluate_all(y_true, s)['auc']:>8.3f}")

# Delete the profiles of 30 percent of all accounts (seeded,
# one mask for both models) and re-score the validation split
# on the damaged graph. The labels and wiring are untouched:
# only the profile rows go to zero, as if those accounts'
# fields never loaded.
damaged = copy.deepcopy(g)
rng = random.Random(99)
dropped = [v for v in range(g.n) if rng.random() < 0.3]
for v in dropped:
    damaged.set_features(v, [0.0] * g.feature_dim)
print(f"\nprofiles deleted for {len(dropped)} of {g.n} accounts "
      f"(seed 99 mask); re-scoring on the damaged graph:")
for name, model in models.items():
    s = [model.predict(damaged, [v])[v] for v in val_ids]
    auc = evaluate_all(y_true, s)["auc"]
    print(f"  {name:<32} damaged-graph AUC {auc:.3f}")
print("\nRead the gap, not just the levels: both models share "
      "the filter and the head, so any difference in how far "
      "the damaged score falls is the augmentation's doing. "
      "One seed and one damage mask only.")
