"""mi.py — Membership inference AUC evaluation for GNN unlearning."""
from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

try:
    from torch_geometric.data import Data
except Exception as exc:
    raise ImportError("torch_geometric is required.") from exc

from .data import ForgetRequest
from .models import get_hidden_embeddings


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def node_membership_auc(
    model: torch.nn.Module,
    eval_data: Data,
    request: ForgetRequest,
    seed: int,
    device: torch.device,
) -> float:
    """Loss-threshold MI attack for node unlearning (Shokri et al. 2017).

    Members  = nodes in the forget set F.
    Non-members = randomly sampled retained nodes of equal size.
    Score = negative loss (higher = more likely member).
    """
    assert request.nodes is not None
    members  = request.nodes.cpu().numpy()
    retained = np.setdiff1d(np.arange(eval_data.num_nodes), members)
    if retained.size == 0:
        return float("nan")

    rng         = np.random.default_rng(seed)
    non_members = rng.choice(retained, size=min(len(members), retained.size), replace=False)

    model.eval()
    eval_data = eval_data.to(device)
    with torch.no_grad():
        out    = model(eval_data.x, eval_data.edge_index).cpu()
    y      = eval_data.y.cpu()
    losses = -out[torch.arange(out.size(0)), y]
    scores = -losses.numpy()   # higher => more likely member

    labels = np.concatenate([np.ones(len(members)), np.zeros(len(non_members))])
    chosen = np.concatenate([scores[members], scores[non_members]])
    return _safe_auc(labels, chosen)


def edge_membership_auc_proxy(
    model: torch.nn.Module,
    eval_data: Data,
    request: ForgetRequest,
    seed: int,
    device: torch.device,
) -> float:

    assert request.edges is not None
    members = request.edges.cpu().numpy()

    existing  = {
        tuple(sorted((int(u), int(v))))
        for u, v in eval_data.edge_index.t().cpu().tolist()
        if int(u) != int(v)
    }
    rng       = np.random.default_rng(seed)
    seen      = set(existing)
    non_members: list = []
    n = eval_data.num_nodes
    while len(non_members) < len(members):
        u = int(rng.integers(0, n))
        v = int(rng.integers(0, n))
        if u == v:
            continue
        e = tuple(sorted((u, v)))
        if e not in seen:
            seen.add(e)
            non_members.append(e)

    emb = get_hidden_embeddings(model, eval_data, device=device)

    def _score(edge: Tuple[int, int]) -> float:
        u, v = edge
        return float(torch.sigmoid((emb[u] * emb[v]).sum()).item())

    m_scores  = np.array([_score(tuple(map(int, e))) for e in members],     dtype=float)
    nm_scores = np.array([_score(e)                  for e in non_members], dtype=float)
    labels    = np.concatenate([np.ones(len(m_scores)), np.zeros(len(nm_scores))])
    scores    = np.concatenate([m_scores, nm_scores])
    return _safe_auc(labels, scores)


def membership_auc(
    model: torch.nn.Module,
    eval_data: Data,
    request: ForgetRequest,
    seed: int,
    device: torch.device,
) -> float:
    """Dispatch to the appropriate MI-AUC computation based on granularity."""
    if request.granularity == "node":
        return node_membership_auc(model, eval_data, request, seed=seed, device=device)
    return edge_membership_auc_proxy(model, eval_data, request, seed=seed, device=device)
