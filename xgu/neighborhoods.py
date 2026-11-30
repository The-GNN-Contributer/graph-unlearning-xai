"""
neighborhoods.py — Architecturally-correct neighbourhood scope computation.
"""
from __future__ import annotations
from typing import Set, Tuple

import torch

try:
    from torch_geometric.data import Data
    from torch_geometric.utils import k_hop_subgraph
except Exception as exc:
    raise ImportError("torch_geometric is required.") from exc

from .data import ForgetRequest

# ── Scope classification ──────────────────────────────────────────────────────
# Backbones whose normalisation coefficients depend on global node degree.
# Per AGU Table 1: these need K+1 hops.
DEGREE_NORMALISED_BACKBONES: Set[str] = {"gcn", "sgc"}

# Backbones with local or learned normalisation (attention, mean, sum).
# Per AGU Table 1: these need K hops.
LOCAL_NORM_BACKBONES: Set[str] = {"gat", "graphsage", "sage", "gin"}


def affected_hops(
    backbone: str,
    num_layers: int,
    scope_mode: str,
    fixed_scope_hops: int = 2,
) -> int:
    """Return the architecturally-correct affected neighbourhood radius.

    Parameters
    ----------
    backbone          : 'gcn' | 'gat' | 'graphsage' | 'sgc' | 'gin'
    num_layers        : number of message-passing layers (L)
    scope_mode        : 'proposal' | 'agu_corrected' | 'fixed'
    fixed_scope_hops  : used only when scope_mode == 'fixed'

    Scope assignment (per AGU Table 1)
    ------------------------------------
      gcn, sgc          : L + 1 hops  (degree-normalised)
      gat, graphsage,
      sage, gin         : L hops      (local/learned normalisation)
    """
    if scope_mode == "fixed":
        return int(fixed_scope_hops)

    key = backbone.lower()
    if scope_mode in {"proposal", "agu_corrected"}:
        if key in DEGREE_NORMALISED_BACKBONES:
            return int(num_layers + 1)   # GCN/SGC: degree cascade adds one hop
        if key in LOCAL_NORM_BACKBONES:
            return int(num_layers)       # GAT/SAGE/GIN: local only
        # Unknown backbone — conservative default
        return int(num_layers)

    raise ValueError(
        f"Unknown scope_mode '{scope_mode}'. "
        "Choose from: proposal, agu_corrected, fixed."
    )


def neighborhood_nodes(
    data: Data, request: ForgetRequest, hops: int
) -> torch.Tensor:
    """Return all nodes within `hops` of the forget-request seed nodes."""
    seeds = request.seed_nodes().long()
    if seeds.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    subset, _, _, _ = k_hop_subgraph(
        seeds, num_hops=hops,
        edge_index=data.edge_index,
        relabel_nodes=False,
        num_nodes=data.num_nodes,
    )
    return subset.cpu().unique()


def outside_neighborhood_mask(
    total_nodes: int, neighborhood: torch.Tensor
) -> torch.Tensor:
    """Boolean mask: True for nodes OUTSIDE the neighbourhood."""
    mask = torch.ones(total_nodes, dtype=torch.bool)
    if neighborhood.numel() > 0:
        mask[neighborhood.long()] = False
    return mask


def request_mask(total_nodes: int, request: ForgetRequest) -> torch.Tensor:
    """Boolean mask: True for the seed nodes of the forget request."""
    mask = torch.zeros(total_nodes, dtype=torch.bool)
    seeds = request.seed_nodes().long()
    if seeds.numel() > 0:
        valid = seeds[seeds < total_nodes]
        mask[valid] = True
    return mask


def edge_set_with_original_ids(
    data: Data, restrict_to_nodes=None,
) -> Set[Tuple[int, int]]:
    """Return undirected edge set using original (pre-pruning) node IDs."""
    edge_pairs = data.edge_index.t().cpu()
    orig = data.orig_n_id.cpu()
    allowed = (None if restrict_to_nodes is None
               else set(int(x) for x in restrict_to_nodes.cpu().tolist()))
    out: Set[Tuple[int, int]] = set()
    for u_l, v_l in edge_pairs.tolist():
        u = int(orig[u_l])
        v = int(orig[v_l])
        if u == v:
            continue
        e = tuple(sorted((u, v)))
        if allowed is None or (e[0] in allowed and e[1] in allowed):
            out.add(e)
    return out
