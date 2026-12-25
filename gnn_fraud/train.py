"""Training loop for GraphSAGE: mini-batches, validation, early stopping."""

from __future__ import annotations

import random

from gnn_fraud.acm import ACMGCN
from gnn_fraud.adgn import AntiSymmetricGNN
from gnn_fraud.agnn import AGNN
from gnn_fraud.appnp import APPNP
from gnn_fraud.arma import GraphARMA
from gnn_fraud.bern import BernNet
from gnn_fraud.cheb import GraphChebyshev
from gnn_fraud.chebii import ChebNetII
from gnn_fraud.dagnn import DAGNN
from gnn_fraud.dropedge import DropEdgeGCN, sample_keep_mask
from gnn_fraud.elastic import ElasticGNN
from gnn_fraud.gdc import GraphDiffusion
from gnn_fraud.gpr import GPRGNN
from gnn_fraud.grand import GraphGRAND
from gnn_fraud.nb import NBDiffusion
from gnn_fraud.cauchy import CauchyDiffusion
from gnn_fraud.gaussian import GaussianDiffusion
from gnn_fraud.stretched import StretchedDiffusion
from gnn_fraud.harmonic import HarmonicDiffusion
from gnn_fraud.cuberoot import CubeRootDiffusion
from gnn_fraud.fourthroot import FourthRootDiffusion
from gnn_fraud.fifthroot import FifthRootDiffusion
from gnn_fraud.sixthroot import SixthRootDiffusion
from gnn_fraud.seventhroot import SeventhRootDiffusion
from gnn_fraud.invsqrt import InvSqrtDiffusion
from gnn_fraud.logdiff import LogDiffusion
from gnn_fraud.powerlaw import PowerLawDiffusion
from gnn_fraud.edge_cls import (
    edge_labels,
    edge_train_val_split,
    full_embeddings,
    train_edge_head,
)
from gnn_fraud.feast import GraphFeaSt
from gnn_fraud.film import GraphFiLM
from gnn_fraud.gat import GraphAttention
from gnn_fraud.ggnn import GGNN
from gnn_fraud.gatv2 import GraphAttentionV2
from gnn_fraud.gcn import GraphConvolution
from gnn_fraud.fagcn import FAGCN
from gnn_fraud.gconv import GraphConvNet
from gnn_fraud.gated import GraphGatedGCN
from gnn_fraud.gen import GraphGEN
from gnn_fraud.gmm import GraphGMM
from gnn_fraud.gcnii import GraphGCNII
from gnn_fraud.gin import GraphIsomorphism
from gnn_fraud.h2gcn import GraphH2GCN
from gnn_fraud.jacobi import JacobiConv
from gnn_fraud.jk import JumpingKnowledgeGCN
from gnn_fraud.leconv import GraphLEConv
from gnn_fraud.lightgcn import LightGCN
from gnn_fraud.linkx import LINKX
from gnn_fraud.mixhop import GraphMixHop
from gnn_fraud.graphnorm import GraphNormGCN
from gnn_fraud.pairnorm import GraphPairNormGCN
from gnn_fraud.pna import GraphPNA
from gnn_fraud.rsage import RelationalGraphSAGE
from gnn_fraud.ngcf import GraphNGCF
from gnn_fraud.s2gc import S2GC
from gnn_fraud.binomial import BinomialDiffusion
from gnn_fraud.katz import KatzDiffusion
from gnn_fraud.ppr import PPRDiffusion
from gnn_fraud.sage import GraphSAGE
from gnn_fraud.sgc import SimpleGraphConvolution
from gnn_fraud.sign import SIGN
from gnn_fraud.tag import GraphTAG
from gnn_fraud.tconv import GraphTransformerConv
from gnn_fraud.temporal import TemporalGraphSAGE
from gnn_fraud.twirls import TWIRLS
from gnn_fraud.gae import GraphAutoEncoder
from gnn_fraud.vnode import VirtualNodeSAGE


def train_val_split(labels: list[int], val_frac: float = 0.2,
                    seed: int = 0) -> tuple[list[int], list[int]]:
    """Stratified train/validation split of node ids."""
    rng = random.Random(seed)
    pos = [i for i, y in enumerate(labels) if y == 1]
    neg = [i for i, y in enumerate(labels) if y == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos_val = max(1, int(len(pos) * val_frac))
    n_neg_val = max(1, int(len(neg) * val_frac))
    val = pos[:n_pos_val] + neg[:n_neg_val]
    train = pos[n_pos_val:] + neg[n_neg_val:]
    rng.shuffle(train)
    return train, val


def _val_loss(model, graph, val_ids: list[int]) -> float:
    import math

    probs = model.predict(graph, val_ids)
    total = 0.0
    for v in val_ids:
        p = min(max(probs[v], 1e-7), 1.0 - 1e-7)
        y = graph.labels[v]
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / len(val_ids)


def _train_loop(
    model,
    graph,
    train_ids: list[int],
    val_ids: list[int],
    k1: int,
    k2: int,
    batch_size: int,
    epochs: int,
    patience: int,
    seed: int,
    pos_weight: float,
):
    """Shared mini-batch loop: early-stop on validation loss, restore best."""
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    # Copy: shuffling must not reorder the caller's list, or training a
    # second model on the same ids would see a different batch sequence.
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels, k1, k2,
                                  pos_weight=pos_weight))
        train_loss = sum(batch_losses) / len(batch_losses)
        val_loss = _val_loss(model, graph, val_ids)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_sage(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    k1: int = 3,
    k2: int = 3,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
    aggregator: str = "mean",
) -> tuple[GraphSAGE, dict]:
    """Train a 2-layer GraphSAGE with neighbor-sampled mini-batches.

    Early-stops on validation loss and restores the best checkpoint.
    Returns (model, history) where history holds per-epoch train/val loss.

    Args:
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to #neg/#pos on the training set (standard for
            imbalanced fraud data).
        aggregator: ``"mean"``, ``"pool"`` (max-pooling aggregator from
            the GraphSAGE paper), or ``"lstm"`` (the paper's LSTM
            aggregator), shared by both layers.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        # Fraud data is imbalanced; a modest upweighting keeps the model
        # from collapsing to the base rate. (The full neg/pos ratio
        # over-corrects and predicts positive for everything.)
        pos_weight = 3.0

    model = GraphSAGE(graph.feature_dim, hidden_dim=hidden_dim, lr=lr,
                      seed=seed, aggregator=aggregator)
    return _train_loop(model, graph, train_ids, val_ids, k1, k2, batch_size,
                       epochs, patience, seed, pos_weight)


def train_gcn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphConvolution, dict]:
    """Train a 2-layer GCN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_sage`, except
    there is no neighbor sampling: GCN's degree normalization needs true
    degrees, so each step embeds the whole graph and scores the batch's
    targets (see :mod:`gnn_fraud.gcn`).

    Args:
        lr: defaults to 0.5, not :func:`train_sage`'s 0.1 -- the
            normalized aggregation shrinks gradients relative to SAGE's
            mean + separate self matrix, and 0.1 underfits badly on the
            dense ring (AUC ~0.48-0.71 vs 0.94 at 0.5).
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphConvolution(graph.feature_dim, hidden_dim=hidden_dim,
                             lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_cheb(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphChebyshev, dict]:
    """Train a 2-layer ChebNet with early stopping on validation loss
    and best-checkpoint restore. Same protocol as :func:`train_gcn`:
    no neighbor sampling, since the degree normalization needs true
    degrees, so each step embeds the whole graph and scores the batch's
    targets (see :mod:`gnn_fraud.cheb`).

    Args:
        lr: defaults to 0.5, like :func:`train_gcn` -- the normalized
            aggregation shrinks gradients, and 0.1 underfits on the
            dense ring.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphChebyshev(graph.feature_dim, hidden_dim=hidden_dim,
                           K=K, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gcnii(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    n_layers: int = 4,
    alpha: float = 0.2,
    lam: float = 0.5,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphGCNII, dict]:
    """Train a GCNII with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gcn`: no
    neighbor sampling, since the degree normalization needs true
    degrees, so each step embeds the whole graph and scores the
    batch's targets (see :mod:`gnn_fraud.gcnii`).

    Args:
        n_layers: GCNII layers after the input GCN layer (default 4,
            so 5 propagation hops in total).
        alpha: initial-residual weight (defaults to 0.2, not the
            paper's 0.1 -- 0.1 lands just under 0.90 AUC on the dense
            ring at 0.894, while 0.2 reaches 0.944); lam:
            identity-mapping decay (``beta_l = log(lam / l + 1)``).
        lr: defaults to 0.1, not :func:`train_gcn`'s 0.5 -- the
            recurrent weight is shared across iterations, so its
            gradient compounds along the recursion and the GCN
            family's larger step degrades the model on the dense
            ring (AUC ~0.83 at 0.5 vs ~0.94 at 0.1).
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphGCNII(graph.feature_dim, hidden_dim=hidden_dim,
                       n_layers=n_layers, alpha=alpha, lam=lam,
                       lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_tag(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphTAG, dict]:
    """Train a 2-layer TAGCN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gcn`: no
    neighbor sampling, since the degree normalization needs true
    degrees, so each step embeds the whole graph and scores the
    batch's targets (see :mod:`gnn_fraud.tag`).

    Args:
        lr: defaults to 0.5, like :func:`train_gcn` -- the normalized
            aggregation shrinks gradients, and 0.1 underfits the GCN
            family on the dense ring.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphTAG(graph.feature_dim, hidden_dim=hidden_dim,
                     K=K, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_mixhop(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphMixHop, dict]:
    """Train a 2-layer MixHop with early stopping on validation loss
    and best-checkpoint restore. Same protocol as :func:`train_tag`:
    no neighbor sampling, since the degree normalization needs true
    degrees, so each step embeds the whole graph and scores the
    batch's targets (see :mod:`gnn_fraud.mixhop`).

    Args:
        lr: defaults to 0.5, like :func:`train_gcn` -- the normalized
            aggregation shrinks gradients, and 0.1 underfits the GCN
            family on the dense ring.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphMixHop(graph.feature_dim, hidden_dim=hidden_dim,
                        K=K, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_sgc(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hops: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[SimpleGraphConvolution, dict]:
    """Train an SGC with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gcn`:
    propagation needs true degrees, so each step embeds the whole graph
    and scores the batch's targets (see :mod:`gnn_fraud.sgc`).

    Args:
        hops: propagation rounds before the linear head (``S^K X``).
            Defaults to 2, matching the two layers of the GCN it
            ablates; 0 degrades exactly to logistic regression on raw
            node features.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = SimpleGraphConvolution(graph.feature_dim, hops=hops,
                                   lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_sign(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hops: int = 2,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[SIGN, dict]:
    """Train a SIGN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_sgc`:
    propagation needs true degrees, so each step embeds the whole graph
    and scores the batch's targets (see :mod:`gnn_fraud.sign`).

    Args:
        hops: deepest propagation round concatenated into the MLP input
            (blocks 0..``hops``). Defaults to 2, matching SGC's depth
            and the two layers of the GCN it ablates; 0 degrades exactly
            to an MLP on raw node features.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = SIGN(graph.feature_dim, hops=hops, hidden_dim=hidden_dim,
                 lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_appnp(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 10,
    alpha: float = 0.1,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[APPNP, dict]:
    """Train an APPNP with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_sgc`:
    propagation needs the whole graph, so each step embeds every node
    and scores the batch's targets (see :mod:`gnn_fraud.appnp`).

    Args:
        steps: personalized PageRank propagation rounds applied to the
            MLP's initial logits. Defaults to 10: the teleport term
            makes deep propagation safe, unlike SGC's 2.
        alpha: teleport probability back to the node's own initial
            logit at each step. Defaults to 0.1, the APPNP paper's
            value.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = APPNP(graph.feature_dim, hidden_dim=hidden_dim, steps=steps,
                  alpha=alpha, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gpr(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 10,
    alpha: float = 0.1,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GPRGNN, dict]:
    """Train a GPR-GNN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_appnp`:
    propagation needs the whole graph, so each step embeds every node
    and scores the batch's targets (see :mod:`gnn_fraud.gpr`).

    Args:
        steps: propagation rounds whose hidden states enter the learned
            weighted sum. Defaults to 10, the GPR-GNN paper's value.
        alpha: teleport probability behind the initial PPR coefficients
            for the learned ``gamma``. Defaults to 0.1.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GPRGNN(graph.feature_dim, hidden_dim=hidden_dim, steps=steps,
                   alpha=alpha, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_bern(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 4,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[BernNet, dict]:
    """Train a BernNet with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gpr`:
    the filter needs the whole graph, so each step embeds every node
    and scores the batch's targets (see :mod:`gnn_fraud.bern`).

    Args:
        K: order of the Bernstein filter (K + 1 learned coefficients,
            a degree-K polynomial in S). Defaults to 4: each forward
            pass tabulates the Bernstein terms in about K^2 / 2
            propagations, so the order is the cost knob as well as
            the capacity knob.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = BernNet(graph.feature_dim, hidden_dim=hidden_dim, K=K,
                    lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_ggnn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 3,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GGNN, dict]:
    """Train a GGNN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gcn`:
    the gated propagation needs the whole graph, so each step embeds
    every node and scores the batch's targets (see
    :mod:`gnn_fraud.ggnn`).

    Args:
        steps: number of gated propagation rounds. The GRU parameters
            are shared across rounds, so this widens the receptive
            field without adding parameters.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GGNN(graph.feature_dim, hidden_dim=hidden_dim, steps=steps,
                 lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gin(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphIsomorphism, dict]:
    """Train a 2-layer GIN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gcn`, except
    the aggregation is an unnormalized sum: ring members (degree ~12)
    produce much larger layer inputs than background nodes (degree ~2),
    so the default step is SAGE's 0.1, not GCN's 0.5 -- the larger
    gradients do not need GCN's compensation, and 0.5 buys nothing:
    it still ranks perfectly here but drives layer-2 eps to -2.19
    (vs -0.03 at 0.1), i.e. the self-weight is doing the work the sum
    should do.

    Args:
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphIsomorphism(graph.feature_dim, hidden_dim=hidden_dim,
                             lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_pna(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphPNA, dict]:
    """Train a 2-layer PNA with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gin`, except
    the aggregation is the PNA multi-aggregator tower: the degree
    scalers need true degrees, so training runs full-batch over the
    whole graph and scores each batch's targets.

    ``delta`` -- the average degree the scalers normalize against --
    is the mean degree over the graph, per the PNA paper (the training
    graph's average degree). The default step is SAGE's 0.1: PNA's
    concatenated towers make the layer inputs larger than GIN's sum,
    so GCN's 0.5 would be too hot here.

    Args:
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    delta = sum(len(graph.neighbors(v)) for v in range(graph.n)) / graph.n
    model = GraphPNA(graph.feature_dim, hidden_dim=hidden_dim,
                     lr=lr, seed=seed, delta=delta)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gat(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    k1: int = 3,
    k2: int = 3,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
    negative_slope: float = 0.2,
    n_heads: int = 1,
) -> tuple[GraphAttention, dict]:
    """Train a 2-layer multi-head GAT with neighbor-sampled mini-batches.

    Same protocol as :func:`train_sage` (early stopping on validation
    loss, best-checkpoint restore). Returns (model, history). Layer 1
    concatenates head outputs; layer 2 averages them (final-layer style,
    per the GAT paper). ``n_heads=1`` is exactly the single-head model.

    Args:
        negative_slope: LeakyReLU slope used in the attention mechanism.
        pos_weight: upweighting of fraud examples in the training loss.
        n_heads: number of independent attention heads per layer.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphAttention(graph.feature_dim, hidden_dim=hidden_dim, lr=lr,
                           seed=seed, negative_slope=negative_slope,
                           n_heads=n_heads)
    return _train_loop(model, graph, train_ids, val_ids, k1, k2, batch_size,
                       epochs, patience, seed, pos_weight)


def train_gatv2(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    k1: int = 3,
    k2: int = 3,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
    negative_slope: float = 0.2,
    n_heads: int = 1,
) -> tuple[GraphAttentionV2, dict]:
    """Train a 2-layer multi-head GATv2 with neighbor-sampled mini-batches.

    Same protocol as :func:`train_gat` (early stopping on validation
    loss, best-checkpoint restore). Returns (model, history). Layer 1
    concatenates head outputs; layer 2 averages them (final-layer style,
    per the GAT paper). ``n_heads=1`` is exactly the single-head model.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphAttentionV2(graph.feature_dim, hidden_dim=hidden_dim, lr=lr,
                             seed=seed, negative_slope=negative_slope,
                             n_heads=n_heads)
    return _train_loop(model, graph, train_ids, val_ids, k1, k2, batch_size,
                       epochs, patience, seed, pos_weight)


def train_temporal(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    k1: int = 3,
    k2: int = 3,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
    log_tau: float | None = None,
) -> tuple[TemporalGraphSAGE, dict]:
    """Train a 2-layer temporal GraphSAGE on a timestamped graph.

    Same protocol as :func:`train_sage` (neighbor-sampled mini-batches,
    early stopping on validation loss, best-checkpoint restore), but each
    layer weights neighbors by recency with a learned decay timescale.
    Raises ``ValueError`` if the graph's edges have no timestamps.

    Args:
        log_tau: initial log-timescale for both layers (τ = exp(log_tau)
            days). Defaults to log(5 days). τ is learned per layer from
            there.
        pos_weight: upweighting of fraud examples in the training loss.
    """
    import math

    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    if log_tau is None:
        log_tau = math.log(5.0)

    model = TemporalGraphSAGE(graph.feature_dim, hidden_dim=hidden_dim,
                              lr=lr, seed=seed, log_tau=log_tau)
    return _train_loop(model, graph, train_ids, val_ids, k1, k2, batch_size,
                       epochs, patience, seed, pos_weight)


def train_hetero(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    k1: int = 3,
    k2: int = 3,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[RelationalGraphSAGE, dict]:
    """Train a 2-layer relational GraphSAGE on a heterogeneous graph.

    Only account nodes are split, scored, and supervised; devices and
    merchants participate in message passing but are never labeled.
    Otherwise the same protocol as :func:`train_sage` (neighbor-sampled
    mini-batches, early stopping on validation loss, best-checkpoint
    restore).
    """
    accounts = graph.account_ids()
    if train_ids is None or val_ids is None:
        tr, va = train_val_split([graph.labels[v] for v in accounts],
                                 seed=seed)
        train_ids, val_ids = [accounts[i] for i in tr], [accounts[i] for i in va]
    if pos_weight is None:
        pos_weight = 3.0

    model = RelationalGraphSAGE(graph.type_dims, hidden_dim=hidden_dim,
                                lr=lr, seed=seed)
    return _train_loop(model, graph, train_ids, val_ids, k1, k2, batch_size,
                       epochs, patience, seed, pos_weight)


def train_edge_cls(
    graph,
    encoder,
    train_edges: list[tuple[int, int]] | None = None,
    val_edges: list[tuple[int, int]] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 40,
    patience: int = 8,
    seed: int = 0,
    pos_weight: float = 1.0,
) -> tuple:
    """Train an edge classifier on top of a frozen GNN encoder.

    The encoder (typically a GraphSAGE trained with :func:`train_sage`)
    is NOT updated here: this freezes what the node model learned and
    trains only the edge head, an MLP over endpoint-pair features
    (see :mod:`gnn_fraud.edge_cls`). Embeddings come from a deterministic
    full-neighborhood forward pass, so inference is reproducible.

    Args:
        graph: the (homogeneous) transaction graph.
        encoder: any model whose ``forward`` returns ``(probs, cache)``
            with ``cache["h2"]`` -- GraphSAGE, GAT, RelationalGraphSAGE,
            and TemporalGraphSAGE all qualify.
        train_edges / val_edges: explicit edge split as (u, v), u < v.
            If omitted, edges are stratified 75/25 with ``seed``.
        pos_weight: multiplier on the loss of ring-internal edges.

    Returns (head, embeddings, history): the trained
    :class:`~gnn_fraud.edge_cls.EdgeHead`, the frozen node embeddings
    (for scoring), and the per-epoch train/val loss history.
    """
    nodes = list(range(graph.n))
    embeddings = full_embeddings(encoder, graph, nodes)
    labels = edge_labels(graph)
    edges = sorted(labels)
    head, history = train_edge_head(
        embeddings, edges, labels, train_edges, val_edges,
        hidden_dim=hidden_dim, lr=lr, batch_size=batch_size,
        epochs=epochs, patience=patience, seed=seed,
        pos_weight=pos_weight)
    return head, embeddings, history


def train_jk(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[JumpingKnowledgeGCN, dict]:
    """Train a JK-GCN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gcn`:
    the normalization needs true degrees, so each step embeds the
    whole graph and scores the batch's targets (see :mod:`gnn_fraud.jk`).

    Args:
        lr: defaults to 0.5, matching :func:`train_gcn` -- the
            normalized aggregation shrinks gradients, and 0.1
            underfits badly on the dense ring.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = JumpingKnowledgeGCN(graph.feature_dim, hidden_dim=hidden_dim,
                                lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_h2gcn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphH2GCN, dict]:
    """Train a 2-layer H2GCN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gcn`:
    propagation needs true degrees, so each step embeds the whole graph
    and scores the batch's targets (see :mod:`gnn_fraud.h2gcn`).

    Args:
        lr: defaults to 0.5, like :func:`train_gcn` -- the normalized
            aggregation shrinks gradients, and 0.1 underfits the GCN
            family on the dense ring.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphH2GCN(graph.feature_dim, hidden_dim=hidden_dim,
                       lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_film(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphFiLM, dict]:
    """Train a 2-layer FiLM-GNN with early stopping on validation loss
    and best-checkpoint restore. Same protocol as :func:`train_gin`:
    the neighbor mean needs true neighborhoods, so each step embeds
    the whole graph and scores the batch's targets (see
    :mod:`gnn_fraud.film`).

    Args:
        lr: defaults to 0.1, like :func:`train_sage`. The aggregation
            is an unnormalized mean plus a bilinear FiLM term whose
            gradient scales with the message magnitude, so the GCN
            family's 0.5 is not needed and risks overshooting the
            scale parameters early, before the messages are useful.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphFiLM(graph.feature_dim, hidden_dim=hidden_dim,
                      lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_arma(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    iters: int = 3,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphARMA, dict]:
    """Train a 2-layer ARMA-GNN with early stopping on validation loss
    and best-checkpoint restore. Same protocol as :func:`train_gcn`:
    the normalized propagation needs true degrees, so each step embeds
    the whole graph and scores the batch's targets (see
    :mod:`gnn_fraud.arma`).

    Args:
        iters: recurrent propagation iterations per layer. The
            recurrent weight is shared across iterations, so this
            widens the receptive field and sharpens the rational
            filter without adding parameters.
        lr: defaults to 0.5, like :func:`train_gcn` -- the normalized
            aggregation shrinks gradients, and 0.1 underfits the GCN
            family on the dense ring.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = GraphARMA(graph.feature_dim, hidden_dim=hidden_dim,
                      iters=iters, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_jacobi(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 4,
    a: float = -0.5,
    b: float = -0.5,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[JacobiConv, dict]:
    """Train a JacobiConv with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_bern`:
    the filter needs the whole graph, so each step embeds every node
    and scores the batch's targets (see :mod:`gnn_fraud.jacobi`).

    Args:
        K: order of the Jacobi filter (K + 1 learned coefficients,
            a degree-K polynomial in S). Each order costs one more
            propagation, so K is the cost knob as well as the
            capacity knob.
        a, b: Jacobi basis parameters, fixed hyperparameters (the
            paper tunes them per dataset, they are not learned).
            Both default to -0.5, the Chebyshev corner: its terms
            are shrinking multiples of the Chebyshev polynomials,
            so their norms stay under 1 and lr 0.5 trains the
            filter, where the Legendre (0, 0) and (1, 1) corners
            land at AUC 0.78-0.85 at every step size tried on the
            dense ring (see :mod:`gnn_fraud.jacobi`).
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = JacobiConv(graph.feature_dim, hidden_dim=hidden_dim, K=K,
                       a=a, b=b, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_dagnn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 10,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 30,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[DAGNN, dict]:
    """Train a DAGNN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gpr`:
    propagation needs the whole graph, so each step embeds every node
    and scores the batch's targets (see :mod:`gnn_fraud.dagnn`).

    Args:
        steps: propagation rounds whose hidden states enter each
            node's adaptive sum. Defaults to 10, the DAGNN paper's
            value; the per-node attention, not a fixed schedule,
            decides how much of each step a node actually uses.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0

    model = DAGNN(graph.feature_dim, hidden_dim=hidden_dim, steps=steps,
                  lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_agnn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[AGNN, dict]:
    """Train an AGNN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_dagnn`:
    propagation needs the whole graph, so each step embeds every
    node and scores the batch's targets (see :mod:`gnn_fraud.agnn`).

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5), not SAGE's: the propagation rounds carry no weight
    matrices of their own, so at lr 0.1 the encoder underfits badly
    (AUC near 0.53 in this repo's experiments).

    Args:
        steps: cosine-attention propagation rounds. Defaults to 2;
            each round re-weights every edge by the current cosine
            similarity of its endpoints under that round's learnable
            temperature beta.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value :func:`train_sage`
            uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = AGNN(graph.feature_dim, hidden_dim=hidden_dim, steps=steps,
                 lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gconv(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 60,
    patience: int = 12,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphConvNet, dict]:
    """Train a 2-layer GraphConv with early stopping on validation
    loss and best-checkpoint restore. Same protocol as
    :func:`train_gin`: the neighbour term is an unnormalized sum, so
    the default step is 0.1, not the GCN family's 0.5.

    Args:
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value :func:`train_sage`
            uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphConvNet(graph.feature_dim, hidden_dim=hidden_dim,
                         lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_leconv(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphLEConv, dict]:
    """Train a 2-layer LEConv difference-convolution model with
    early stopping on validation loss and best-checkpoint restore.
    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5), and the step size is not a detail here: at lr
    0.05-0.1 the model stalls at AUC ~0.67 on the seed-7 dense
    ring on both split protocols, while lr 0.5 reaches AUC
    0.994-1.000 - the difference term's gradients are degree-scaled
    and the small steps never move the diff matrices far enough.

    Args:
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value :func:`train_sage`
            uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphLEConv(graph.feature_dim, hidden_dim=hidden_dim,
                        lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_fagcn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 2,
    lr: float = 0.25,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[FAGCN, dict]:
    """Train a FAGCN with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_gpr`:
    propagation needs the whole graph, so each step embeds every
    node and scores the batch's targets (see :mod:`gnn_fraud.fagcn`).

    Args:
        steps: frequency-adaptive propagation rounds. Defaults to 2.
        lr: defaults to 0.25 - 0.5 overshoots the shared alpha
            (it receives the summed gradient from both steps and
            runs to 1.98, AUC 0.870), 0.1 underfits the encoder.
        pos_weight: defaults to 3.0, as in :func:`train_sage`.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = FAGCN(graph.feature_dim, hidden_dim=hidden_dim, steps=steps,
                  lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_chebii(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 4,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[ChebNetII, dict]:
    """Train a ChebNetII with early stopping on validation loss and
    best-checkpoint restore. Same protocol as :func:`train_bern`:
    the filter needs the whole graph, so each step embeds every node
    and scores the batch's targets (see :mod:`gnn_fraud.chebii`).

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5), like BernNet and JacobiConv at its Chebyshev corner:
    the Chebyshev terms are bounded on the spectrum, so the value
    parameters train at the same step.

    Args:
        K: order of the interpolated filter (K + 1 learned values at
            the Chebyshev nodes, a degree-K polynomial in S). Each
            order costs one more propagation.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = ChebNetII(graph.feature_dim, hidden_dim=hidden_dim, K=K,
                      lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gdc(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 6,
    t_init: float = 2.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphDiffusion, dict]:
    """Train a GDC heat-kernel diffusion model with early stopping
    on validation loss and best-checkpoint restore. Same protocol
    as :func:`train_bern`: the diffusion needs the whole graph, so
    each step embeds every node and scores the batch's targets
    (see :mod:`gnn_fraud.gdc`).

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5), like the other propagation models: the normalized
    propagation shrinks gradients, and the learned log-time trains
    at the same step.

    Args:
        K: truncation order of the heat kernel (powers 0..K enter
            the diffusion). Each order costs one more propagation.
        t_init: initial diffusion time; the Poisson weights start
            centered near 2 hops and ``log_t`` is learned from there.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                           K=K, lr=lr, seed=seed, t_init=t_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_s2gc(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[S2GC, dict]:
    """Train an S2GC averaged-propagation model with early stopping
    on validation loss and best-checkpoint restore. Same protocol
    as :func:`train_gdc`: the propagation needs the whole graph, so
    each step embeds every node and scores the batch's targets
    (see :mod:`gnn_fraud.s2gc`).

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5), like the other propagation models: the normalized
    propagation shrinks gradients.

    Args:
        K: propagation order; powers 0..K are averaged, so each
            order costs one more propagation and dilutes the node's
            own state to weight 1 / (K + 1) in the mix.
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = S2GC(graph.feature_dim, hidden_dim=hidden_dim,
                 K=K, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_dropedge(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    keep_prob: float = 0.8,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[DropEdgeGCN, dict]:
    """Train a DropEdge GCN with early stopping on validation loss
    and best-checkpoint restore. Same protocol as
    :func:`train_gcn` (see :mod:`gnn_fraud.dropedge`), except a
    fresh kept-edge mask is sampled once per epoch and shared by
    that epoch's batches - the paper's per-epoch resampling.
    Validation and scoring always use the full graph.

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5): the normalized propagation shrinks gradients.

    Args:
        keep_prob: per-edge keep probability for each epoch's
            mask. ``keep_prob=1.0`` trains exactly the plain GCN.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = DropEdgeGCN(graph.feature_dim, hidden_dim=hidden_dim,
                        keep_prob=keep_prob, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    mask_rng = random.Random(seed + 7919)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        keep = sample_keep_mask(graph, keep_prob, mask_rng)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight, keep=keep))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_lightgcn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    emb_dim: int = 16,
    K: int = 3,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[LightGCN, dict]:
    """Train a LightGCN structure-only model with early stopping
    on validation loss and best-checkpoint restore. Same protocol
    as :func:`train_s2gc`: the propagation needs the whole graph,
    so each step propagates every embedding and scores the batch's
    targets (see :mod:`gnn_fraud.lightgcn`). The model takes no
    node features at all - the embeddings are per node, sized from
    ``graph.n`` - so it is transductive by construction.

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5), like the other propagation models: the normalized
    propagation shrinks gradients.

    Args:
        K: propagation order; powers 0..K are averaged, so a
            node's own embedding enters its final state at weight
            1 / (K + 1).
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = LightGCN(graph.n, emb_dim=emb_dim, K=K, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_vnode(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 60,
    patience: int = 12,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[VirtualNodeSAGE, dict]:
    """Train a virtual-node GraphSAGE model with early stopping
    on validation loss and best-checkpoint restore. Same protocol
    as :func:`train_gin`: the global mean needs the whole graph,
    so each step embeds every node and scores the batch's targets
    (see :mod:`gnn_fraud.vnode`).

    The default schedule is GIN's (60 epochs, patience 12,
    lr 0.1): the neighbor mean does not shrink gradients the way
    the symmetric normalization does, so the GCN family's lr 0.5
    is not needed.

    Args:
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = VirtualNodeSAGE(graph.feature_dim, hidden_dim=hidden_dim,
                            lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_linkx(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[LINKX, dict]:
    """Train a LINKX model with early stopping on validation loss
    and best-checkpoint restore. Same protocol as
    :func:`train_s2gc`, except the model is built for this graph's
    node count: the structure branch has one weight column per
    account (see :mod:`gnn_fraud.linkx`), so it cannot transfer
    to a graph of a different size.

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5).

    Args:
        pos_weight: upweighting of fraud examples in the training loss.
            Defaults to 3.0, the same value :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = LINKX(graph.feature_dim, graph.n, hidden_dim=hidden_dim,
                  lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_tconv(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphTransformerConv, dict]:
    """Train a TransformerConv dot-product attention model with
    early stopping on validation loss and best-checkpoint
    restore. Same protocol as :func:`train_gat`: attention needs
    the whole graph, so each step scores the batch's targets
    from a full-graph forward (see :mod:`gnn_fraud.tconv`).

    The default schedule is the GCN family's (100 epochs,
    patience 25, lr 0.5): at lr 0.1 the model underfits badly
    on the seed-7 dense ring (AUC 0.611, against 0.972 at
    lr 0.5), because both layers are attention layers and the
    query/key gradients are scaled by 1 / sqrt(d).

    Args:
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphTransformerConv(graph.feature_dim,
                                 hidden_dim=hidden_dim, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_pairnorm(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    n_layers: int = 2,
    scale: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphPairNormGCN, dict]:
    """Train a PairNorm GCN with early stopping on validation loss
    and best-checkpoint restore. Same protocol as
    :func:`train_gcn`: the normalization needs the whole graph,
    so each step embeds every node and scores the batch's targets
    (see :mod:`gnn_fraud.pairnorm`).

    The default schedule is the GCN family's (100 epochs,
    patience 25, lr 0.5).

    Args:
        n_layers: depth of the GCN stack; each layer is followed
            by its own PairNorm, so the total pairwise distance
            of the embeddings is reset to ``scale^2 * n^2`` after
            every layer at any depth.
        scale: the PairNorm target scale ``s``.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphPairNormGCN(graph.feature_dim, hidden_dim=hidden_dim,
                             n_layers=n_layers, scale=scale, lr=lr,
                             seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_graphnorm(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    n_layers: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphNormGCN, dict]:
    """Train a GraphNorm GCN with early stopping on validation
    loss and best-checkpoint restore. Same protocol as
    :func:`train_pairnorm`: the normalization needs the whole
    graph, so each step embeds every node and scores the batch's
    targets (see :mod:`gnn_fraud.graphnorm`).

    The default schedule is the GCN family's (100 epochs,
    patience 25, lr 0.5).

    Args:
        n_layers: depth of the GCN stack; each layer is followed
            by its own GraphNorm with learnable per-dimension
            alpha, gamma and beta.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphNormGCN(graph.feature_dim, hidden_dim=hidden_dim,
                         n_layers=n_layers, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gmm(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    n_kernels: int = 4,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphGMM, dict]:
    """Train a MoNet / GMMConv model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as :func:`train_graphnorm`: the degree pseudo-coordinates
    need the whole graph, so each step embeds every node and
    scores the batch's targets (see :mod:`gnn_fraud.gmm`).

    The default schedule is the GCN family's (100 epochs,
    patience 25, lr 0.5).

    Args:
        n_kernels: Gaussian kernels per layer, each with its
            own centre, width and weight matrix.
        pos_weight: upweighting of fraud examples in the
            training loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphGMM(graph.feature_dim, hidden_dim=hidden_dim,
                     n_kernels=n_kernels, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_ngcf(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphNGCF, dict]:
    """Train an NGCF interaction-propagation model with early
    stopping on validation loss and best-checkpoint restore. Same
    protocol as :func:`train_s2gc`: the propagation needs the
    whole graph, so each step embeds every node and scores the
    batch's targets (see :mod:`gnn_fraud.ngcf`).

    The default schedule is the GCN family's (100 epochs,
    patience 25, lr 0.5), like the other propagation models: the
    normalised propagation shrinks gradients.

    Args:
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphNGCF(graph.feature_dim, hidden_dim=hidden_dim,
                      lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gated(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 60,
    patience: int = 12,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphGatedGCN, dict]:
    """Train a 2-layer GatedGCN with early stopping on validation
    loss and best-checkpoint restore. Same protocol as
    :func:`train_gconv`: the gates need true neighborhoods, so each
    step embeds the whole graph and scores the batch's targets
    (see :mod:`gnn_fraud.gated`).

    Args:
        lr: defaults to 0.1, like :func:`train_gconv` - the neighbour
            sum is unnormalized, so the GCN family's 0.5 is not
            needed.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphGatedGCN(graph.feature_dim, hidden_dim=hidden_dim,
                          lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gen(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    beta_init: float = 1.0,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 60,
    patience: int = 12,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphGEN, dict]:
    """Train a 2-layer GENConv model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as :func:`train_gconv`: the softmax aggregation needs true
    neighborhoods, so each step embeds the whole graph and
    scores the batch's targets (see :mod:`gnn_fraud.gen`).

    Args:
        beta_init: initial softmax-aggregation temperature for
            both layers. 1.0 starts between the mean (0) and the
            max (large positive); the optimizer moves it.
        lr: defaults to 0.1, like :func:`train_gconv` - the
            aggregation is a weighted mean, so its scale is
            mean-like and the GCN family's 0.5 is not needed.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphGEN(graph.feature_dim, hidden_dim=hidden_dim,
                     beta_init=beta_init, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_acm(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 150,
    patience: int = 40,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[ACMGCN, dict]:
    """Train an ACM-GCN adaptive channel mixing model with early
    stopping on validation loss and best-checkpoint restore. Same
    protocol as :func:`train_s2gc`: the propagation needs the
    whole graph, so each step embeds every node and scores the
    batch's targets (see :mod:`gnn_fraud.acm`).

    The default schedule is longer than the GCN family's
    (150 epochs, patience 40, lr 0.5): at the 100-epoch schedule
    the mixing matrices are still near their uniform start when
    early stopping fires and the model stalls near AUC 0.57,
    while the longer schedule lets the first step's mix separate
    and the model reaches the GCN family's range.

    Args:
        steps: number of adaptive channel mixing steps. Each
            step carries its own mixing matrix, so a second step
            can mix differently from the first.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = ACMGCN(graph.feature_dim, hidden_dim=hidden_dim,
                   steps=steps, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_elastic(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 2,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    alpha: float = 0.1,
    tau: float = 0.05,
    pos_weight: float | None = None,
) -> tuple[ElasticGNN, dict]:
    """Train an Elastic GNN with early stopping on validation
    loss and best-checkpoint restore. Same protocol as
    :func:`train_gcn`: the propagation needs the whole graph,
    so each step embeds every node and scores the batch's
    targets (see :mod:`gnn_fraud.elastic`).

    Args:
        steps: number of elastic propagation steps.
        alpha: teleport weight back to the encoded state at
            each step.
        tau: soft-threshold on the disagreement channel.
            Disagreements below tau are smoothed away, larger
            ones survive reduced by tau.
        pos_weight: upweighting of fraud examples in the
            training loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = ElasticGNN(graph.feature_dim, hidden_dim=hidden_dim,
                       steps=steps, lr=lr, seed=seed,
                       alpha=alpha, tau=tau)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_twirls(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 6,
    lr: float = 1.0,
    batch_size: int = 64,
    epochs: int = 150,
    patience: int = 40,
    seed: int = 0,
    step_size: float = 0.5,
    lam: float = 1.0,
    pos_weight: float | None = None,
) -> tuple[TWIRLS, dict]:
    """Train a TWIRLS-style energy-propagation model with
    early stopping on validation loss and best-checkpoint
    restore. Same protocol as :func:`train_elastic`: the
    propagation needs the whole graph, so each step embeds
    every node and scores the batch's targets (see
    :mod:`gnn_fraud.twirls`).

    The default schedule is longer and hotter than the GCN
    family's (150 epochs, patience 40, lr 1.0): the
    propagation shrinks gradients the way the multi-head
    GAT's averaged heads do, and the encoder needs the
    larger step. At the GCN family's lr 0.5 and 100 epochs
    the model underfits (AUC 0.852 on the seed-7 dense
    ring, against 0.917 on this schedule).

    Args:
        steps: number of energy-descent propagation steps.
        step_size: gradient-descent step on the energy.
        lam: weight of the Dirichlet disagreement term
            against the fidelity term.
        pos_weight: upweighting of fraud examples in the
            training loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = TWIRLS(graph.feature_dim, hidden_dim=hidden_dim,
                   steps=steps, lr=lr, seed=seed,
                   step_size=step_size, lam=lam)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gae(
    train_graph,
    train_pos: list,
    val_pos: list,
    hidden_dim: int = 16,
    emb_dim: int = 16,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    neg_ratio: int = 1,
    held_out: list | None = None,
) -> tuple[GraphAutoEncoder, dict]:
    """Train a Graph Autoencoder for link prediction with early
    stopping on validation link loss and best-checkpoint restore.

    The caller splits first with :func:`gnn_fraud.gae.link_split`:
    ``train_graph`` must NOT contain the validation edges, or the
    encoder sees the links it is asked to predict. Negatives are
    re-sampled every epoch (seeded, so the run is deterministic),
    ``neg_ratio`` per positive, and never include ``held_out``
    pairs or any edge of the full graph the caller passes there -
    pass the validation positives (and any other true links the
    training graph omits) as ``held_out`` so they are never trained
    against as negatives. Validation loss is on the fixed
    validation positives against a fixed negative set.

    The default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5): the normalized propagation shrinks gradients.
    Each epoch mini-batches the pairs (batch_size at a time); every
    mini-batch still runs the full-graph forward, since a pair's
    embeddings depend on both endpoints' neighborhoods.
    """
    import math as _math

    from gnn_fraud.gae import sample_negative_edges

    if neg_ratio < 1:
        raise ValueError("neg_ratio must be at least 1")
    exclude = set(held_out) if held_out else set()
    exclude |= set(val_pos)
    model = GraphAutoEncoder(train_graph.feature_dim,
                             hidden_dim=hidden_dim, emb_dim=emb_dim,
                             lr=lr, seed=seed)
    val_neg = sample_negative_edges(train_graph, len(val_pos),
                                    seed=seed + 7919, exclude=exclude)
    val_pairs = list(val_pos) + val_neg
    val_labels = [1] * len(val_pos) + [0] * len(val_neg)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for epoch in range(epochs):
        neg = sample_negative_edges(
            train_graph, neg_ratio * len(train_pos),
            seed=seed * 100003 + epoch, exclude=exclude)
        pairs = list(train_pos) + neg
        labels = [1] * len(train_pos) + [0] * len(neg)
        order = list(range(len(pairs)))
        random.Random(seed + epoch).shuffle(order)
        pairs = [pairs[i] for i in order]
        labels = [labels[i] for i in order]
        batch_losses = []
        for i in range(0, len(pairs), batch_size):
            batch_losses.append(model.train_batch(
                train_graph, pairs[i:i + batch_size],
                labels[i:i + batch_size]))
        history["train_loss"].append(
            sum(batch_losses) / len(batch_losses))
        probs = model.predict_links(train_graph, val_pairs)
        val_loss = 0.0
        for p, y in zip(probs, val_labels):
            p = min(max(p, 1e-7), 1.0 - 1e-7)
            val_loss += -(_math.log(p) if y else _math.log(1.0 - p))
        val_loss /= len(val_pairs)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_adgn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    steps: int = 3,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    step_size: float = 0.5,
    gamma: float = 0.1,
    pos_weight: float | None = None,
) -> tuple[AntiSymmetricGNN, dict]:
    """Train an ADGN anti-symmetric propagation model with
    early stopping on validation loss and best-checkpoint
    restore. Same protocol as :func:`train_elastic`: the
    propagation needs the whole graph, so each step embeds
    every node and scores the batch's targets (see
    :mod:`gnn_fraud.adgn`).

    Args:
        steps: number of anti-symmetric propagation steps,
            all sharing one matrix W.
        step_size: Euler step size of the discretized ODE.
        gamma: damping on the node's own state inside the
            update. Zero removes it, so at W = 0 as well the
            propagation is exactly the identity.
        pos_weight: upweighting of fraud examples in the
            training loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = AntiSymmetricGNN(graph.feature_dim, hidden_dim=hidden_dim,
                             steps=steps, lr=lr, seed=seed,
                             step_size=step_size, gamma=gamma)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_ppr(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    alpha_init: float = 0.15,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[PPRDiffusion, dict]:
    """Train a PPR diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_gdc: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = PPRDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                         K=K, lr=lr, seed=seed, alpha_init=alpha_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_katz(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    beta_init: float = 0.8,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[KatzDiffusion, dict]:
    """Train a Katz diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_ppr: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = KatzDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                          K=K, lr=lr, seed=seed, beta_init=beta_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_rgcn(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    num_bases: int = 2,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 60,
    patience: int = 12,
    seed: int = 0,
    pos_weight: float | None = None,
):
    """Train a 2-layer R-GCN (basis decomposition) on a heterogeneous
    graph. Only accounts are split and scored; the layer is a
    full-graph operator, so each step embeds every node and scores
    the batch's targets, like :func:`train_sgc`. Early stopping on
    validation loss with best-checkpoint restore."""
    from gnn_fraud.rgcn import RelationalGCN

    accounts = graph.account_ids()
    if train_ids is None or val_ids is None:
        tr, va = train_val_split([graph.labels[v] for v in accounts],
                                 seed=seed)
        train_ids = [accounts[i] for i in tr]
        val_ids = [accounts[i] for i in va]
    if pos_weight is None:
        pos_weight = 3.0
    model = RelationalGCN(graph.type_dims, hidden_dim=hidden_dim,
                          num_bases=num_bases, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_feast(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    num_kernels: int = 3,
    lr: float = 0.1,
    batch_size: int = 64,
    epochs: int = 60,
    patience: int = 12,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphFeaSt, dict]:
    """Train a 2-layer FeaStNet with early stopping on validation
    loss and best-checkpoint restore. Same protocol as
    :func:`train_gen`: the feature-steered routing needs true
    neighborhoods, so each step embeds the whole graph and scores
    the batch's targets (see :mod:`gnn_fraud.feast`).

    Args:
        num_kernels: message kernels per layer, each with its own
            matrix and its share of every pair's assignment.
        lr: defaults to 0.1, like :func:`train_gconv` - the
            aggregation is an unnormalized sum, so its scale is
            sum-like and the GCN family's 0.5 is not needed.
        pos_weight: upweighting of fraud examples in the training
            loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphFeaSt(graph.feature_dim, hidden_dim=hidden_dim,
                       num_kernels=num_kernels, lr=lr, seed=seed)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_binomial(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    p_init: float = 0.5,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[BinomialDiffusion, dict]:
    """Train a binomial diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_katz: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = BinomialDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, p_init=p_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_grand(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 5,
    drop_rate: float = 0.5,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GraphGRAND, dict]:
    """Train a GRAND model with early stopping on validation
    loss and best-checkpoint restore. Same protocol as
    :func:`train_s2gc`: the propagation needs the whole graph,
    so each step embeds every node and scores the batch's
    targets (see :mod:`gnn_fraud.grand`). Validation loss is
    computed by `predict`, which never drops, so the checkpoint
    is selected on the deterministic model that will be scored.

    Args:
        K: propagation order; powers 0..K are averaged.
        drop_rate: DropNode rate, the probability each node's
            profile is zeroed for a training batch. 0.0 trains
            the identical architecture with no augmentation.
        lr: defaults to 0.5, the GCN family's schedule, like
            the other propagation models.
        pos_weight: upweighting of fraud examples in the
            training loss. Defaults to 3.0, the same value
            :func:`train_sage` uses.
    """
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GraphGRAND(graph.feature_dim, hidden_dim=hidden_dim,
                       K=K, lr=lr, seed=seed, drop_rate=drop_rate)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

def train_nb(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    p_init: float = 0.4,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[NBDiffusion, dict]:
    """Train a negative-binomial diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_binomial: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = NBDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, p_init=p_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_powerlaw(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[PowerLawDiffusion, dict]:
    """Train a power-law diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_nb: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = PowerLawDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_cauchy(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 0.1,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[CauchyDiffusion, dict]:
    """Train a Cauchy diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_powerlaw: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = CauchyDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_gaussian(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 0.05,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[GaussianDiffusion, dict]:
    """Train a Gaussian diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_cauchy: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = GaussianDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_stretched(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[StretchedDiffusion, dict]:
    """Train a root-exponential diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_gaussian: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = StretchedDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_harmonic(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[HarmonicDiffusion, dict]:
    """Train a harmonic diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_gaussian: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = HarmonicDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_invsqrt(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[InvSqrtDiffusion, dict]:
    """Train an inverse-square-root diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_harmonic: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = InvSqrtDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_logdiff(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[LogDiffusion, dict]:
    """Train a logarithmic diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_harmonic: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = LogDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                         K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_cuberoot(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[CubeRootDiffusion, dict]:
    """Train a cube-root diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_invsqrt: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = CubeRootDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_fourthroot(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[FourthRootDiffusion, dict]:
    """Train a fourth-root diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_cuberoot: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = FourthRootDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_fifthroot(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[FifthRootDiffusion, dict]:
    """Train a fifth-root diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_fourthroot: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = FifthRootDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_sixthroot(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[SixthRootDiffusion, dict]:
    """Train a sixth-root diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_fifthroot: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = SixthRootDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def train_seventhroot(
    graph,
    train_ids: list[int] | None = None,
    val_ids: list[int] | None = None,
    hidden_dim: int = 16,
    K: int = 10,
    s_init: float = 1.0,
    lr: float = 0.5,
    batch_size: int = 64,
    epochs: int = 100,
    patience: int = 25,
    seed: int = 0,
    pos_weight: float | None = None,
) -> tuple[SeventhRootDiffusion, dict]:
    """Train a sixth-root diffusion model with early stopping on
    validation loss and best-checkpoint restore. Same protocol
    as train_sixthroot: propagation needs the whole graph, so each
    step embeds every node and scores the batch's targets.
    Default schedule is the GCN family's (100 epochs, patience
    25, lr 0.5)."""
    if train_ids is None or val_ids is None:
        train_ids, val_ids = train_val_split(graph.labels, seed=seed)
    if pos_weight is None:
        pos_weight = 3.0
    model = SeventhRootDiffusion(graph.feature_dim, hidden_dim=hidden_dim,
                              K=K, lr=lr, seed=seed, s_init=s_init)
    labels = {v: graph.labels[v] for v in train_ids}
    rng = random.Random(seed)
    train_ids = list(train_ids)
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    for _ in range(epochs):
        rng.shuffle(train_ids)
        batch_losses = []
        for i in range(0, len(train_ids), batch_size):
            batch = train_ids[i:i + batch_size]
            batch_losses.append(
                model.train_batch(graph, batch, labels,
                                  pos_weight=pos_weight))
        history["train_loss"].append(sum(batch_losses) / len(batch_losses))
        val_loss = _val_loss(model, graph, val_ids)
        history["val_loss"].append(val_loss)
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = model.state_dict()
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history
