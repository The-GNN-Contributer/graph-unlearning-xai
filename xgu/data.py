"""data.py — Dataset loading (Planetoid, Coauthor, Amazon), forget requests."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from torch_geometric.data import Data
    from torch_geometric.datasets import Amazon, Coauthor, Planetoid
    from torch_geometric.utils import subgraph, to_undirected
except Exception as exc:
    raise ImportError("torch_geometric is required.") from exc

# ── Dataset name maps ─────────────────────────────────────────────────────────

PLANETOID_MAP: Dict[str, str] = {
    "cora":     "Cora",
    "citeseer": "CiteSeer",
    "pubmed":   "PubMed",
}

COAUTHOR_MAP: Dict[str, str] = {
    "cs":      "CS",
    "physics": "Physics",
}

# Amazon co-purchase graphs: product-interaction networks (different structure
# from citation/coauthorship graphs — adds diversity to the benchmark).
AMAZON_MAP: Dict[str, str] = {
    "amazon-computers": "Computers",
    "amazon-photo":     "Photo",
    "computers":        "Computers",
    "photo":            "Photo",
}

ALL_DATASETS = sorted(list(PLANETOID_MAP) + list(COAUTHOR_MAP) + list(AMAZON_MAP))


# ── Forget request ────────────────────────────────────────────────────────────

@dataclass
class ForgetRequest:
    granularity: str          # "node" | "edge"
    nodes: Optional[torch.Tensor] = None
    edges: Optional[torch.Tensor] = None  # shape [m, 2] original node IDs

    def seed_nodes(self) -> torch.Tensor:
        if self.granularity == "node":
            assert self.nodes is not None
            return self.nodes.unique().cpu()
        assert self.edges is not None
        return self.edges.reshape(-1).unique().cpu()

    def request_ids(self) -> List[int]:
        if self.granularity == "node":
            return [int(x) for x in self.nodes.cpu().tolist()] if self.nodes is not None else []
        assert self.edges is not None
        ids: List[int] = []
        for u, v in self.edges.cpu().tolist():
            ids.extend([int(u), int(v)])
        return sorted(set(ids))


# ── Reproducibility ───────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Split helpers ─────────────────────────────────────────────────────────────

def _stratified_masks(
    y: torch.Tensor, seed: int,
    train_ratio: float = 0.6, val_ratio: float = 0.2
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stratified random split so every class appears in every split."""
    rng = np.random.default_rng(seed)
    y_np = y.cpu().numpy()
    n = y.size(0)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)
    for cls in np.unique(y_np):
        idx = np.where(y_np == cls)[0]
        rng.shuffle(idx)
        n_train = max(1, int(len(idx) * train_ratio))
        n_val   = max(1, int(len(idx) * val_ratio))
        train_mask[idx[:n_train]]             = True
        val_mask[idx[n_train:n_train + n_val]] = True
        test_mask[idx[n_train + n_val:]]      = True
    # push any node not assigned (rounding edge case) into test
    test_mask[~(train_mask | val_mask | test_mask)] = True
    return train_mask, val_mask, test_mask


def _ensure_masks(data: Data, seed: int) -> Data:
    """Attach train/val/test masks if the dataset doesn't provide them."""
    needs_split = (
        not hasattr(data, "train_mask")
        or data.train_mask is None
        or data.train_mask.sum() == 0
    )
    if needs_split:
        tm, vm, xm = _stratified_masks(data.y, seed=seed)
        data.train_mask = tm
        data.val_mask   = vm
        data.test_mask  = xm
    return data


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(name: str, root: str, seed: int) -> Data:
    """Load a graph dataset, ensure masks, and attach bookkeeping fields.

    Supported datasets
    ------------------
    Planetoid : cora, citeseer, pubmed
    Coauthor  : cs, physics
    Amazon    : amazon-computers (alias: computers), amazon-photo (alias: photo)
    """
    key = name.lower()
    if key in PLANETOID_MAP:
        ds   = Planetoid(root=root, name=PLANETOID_MAP[key])
        data = ds[0]
    elif key in COAUTHOR_MAP:
        ds   = Coauthor(root=root, name=COAUTHOR_MAP[key])
        data = ds[0]
        data = _ensure_masks(data, seed)
    elif key in AMAZON_MAP:
        ds   = Amazon(root=root, name=AMAZON_MAP[key])
        data = ds[0]
        data = _ensure_masks(data, seed)
    else:
        raise ValueError(
            f"Unsupported dataset: '{name}'.\n"
            f"Valid choices: {ALL_DATASETS}"
        )

    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    # bookkeeping for node-id remapping after pruning
    data.orig_n_id       = torch.arange(data.num_nodes, dtype=torch.long)
    data.original_num_nodes = int(data.num_nodes)
    return data


def clone_data(data: Data) -> Data:
    cloned = data.clone()
    cloned.orig_n_id         = data.orig_n_id.clone()
    cloned.original_num_nodes = int(data.original_num_nodes)
    return cloned


# ── Forget-request sampling ───────────────────────────────────────────────────

def unique_undirected_edges(edge_index: torch.Tensor) -> torch.Tensor:
    pairs  = edge_index.t().cpu().numpy()
    unique = sorted({tuple(sorted((int(u), int(v)))) for u, v in pairs if int(u) != int(v)})
    if not unique:
        return torch.empty((0, 2), dtype=torch.long)
    return torch.tensor(unique, dtype=torch.long)


def sample_forget_request(
    data: Data, granularity: str, ratio: float, seed: int
) -> ForgetRequest:
    rng = np.random.default_rng(seed)
    if granularity == "node":
        m     = max(1, int(data.num_nodes * ratio))
        nodes = rng.choice(np.arange(data.num_nodes), size=m, replace=False)
        return ForgetRequest(granularity="node",
                             nodes=torch.tensor(nodes, dtype=torch.long))
    if granularity == "edge":
        ue = unique_undirected_edges(data.edge_index)
        if ue.numel() == 0:
            raise ValueError("Graph has no edges to forget.")
        m      = max(1, int(ue.size(0) * ratio))
        chosen = rng.choice(np.arange(ue.size(0)), size=m, replace=False)
        return ForgetRequest(granularity="edge",
                             edges=ue[torch.tensor(chosen, dtype=torch.long)])
    raise ValueError(f"Unknown granularity: '{granularity}'")


# ── Graph pruning (apply forget request) ─────────────────────────────────────

def _apply_node_prune(
    data: Data, forget_nodes: torch.Tensor
) -> Tuple[Data, torch.Tensor]:
    forget_nodes = forget_nodes.cpu().long().unique()
    keep_mask    = torch.ones(data.num_nodes, dtype=torch.bool)
    keep_mask[forget_nodes] = False
    keep_nodes   = keep_mask.nonzero(as_tuple=False).view(-1)

    sub_ei, _ = subgraph(keep_nodes, data.edge_index,
                         relabel_nodes=True, num_nodes=data.num_nodes)
    pruned = Data(
        x=data.x[keep_nodes].clone(),
        edge_index=sub_ei,
        y=data.y[keep_nodes].clone(),
    )
    for m_name in ["train_mask", "val_mask", "test_mask"]:
        if hasattr(data, m_name) and getattr(data, m_name) is not None:
            setattr(pruned, m_name, getattr(data, m_name)[keep_nodes].clone())

    pruned.orig_n_id         = data.orig_n_id[keep_nodes].clone()
    pruned.original_num_nodes = int(data.original_num_nodes)
    return pruned, keep_nodes


def _apply_edge_prune(data: Data, forget_edges: torch.Tensor) -> Data:
    forget_set = {
        tuple(sorted((int(u), int(v))))
        for u, v in forget_edges.cpu().tolist()
    }
    keep = [
        i for i, (u, v) in enumerate(data.edge_index.t().cpu().tolist())
        if tuple(sorted((int(u), int(v)))) not in forget_set
    ]
    pruned = clone_data(data)
    pruned.edge_index = data.edge_index[:, torch.tensor(keep, dtype=torch.long)]
    return pruned


def apply_forget_request(
    data: Data, request: ForgetRequest
) -> Tuple[Data, Dict[str, torch.Tensor]]:
    if request.granularity == "node":
        assert request.nodes is not None
        pruned, keep = _apply_node_prune(data, request.nodes)
        return pruned, {"keep_nodes": keep}
    assert request.edges is not None
    return _apply_edge_prune(data, request.edges), {}


def masked_eval_graph(original_data: Data, request: ForgetRequest) -> Data:
    """Graph aligned to original node IDs for MI evaluation.

    Node requests: forget nodes are set to zero features with edges removed.
    Edge requests: forget edges are removed but nodes remain.
    """
    data = clone_data(original_data)
    if request.granularity == "node":
        assert request.nodes is not None
        fv = request.nodes.cpu().long().unique()
        data.x = data.x.clone()
        data.x[fv] = 0.0
        fset = set(int(x) for x in fv.tolist())
        pairs = data.edge_index.t().cpu().tolist()
        keep  = [i for i, (u, v) in enumerate(pairs)
                 if int(u) not in fset and int(v) not in fset]
        data.edge_index = data.edge_index[:, torch.tensor(keep, dtype=torch.long)]
        return data
    assert request.edges is not None
    return _apply_edge_prune(data, request.edges)


# ── Attribution alignment helpers ─────────────────────────────────────────────

def align_node_scores_to_original(data: Data, scores: torch.Tensor) -> torch.Tensor:
    """Map scores from pruned-graph indices to original-graph indices."""
    out = torch.zeros(int(data.original_num_nodes),
                      dtype=scores.dtype, device=scores.device)
    out[data.orig_n_id.to(scores.device)] = scores
    return out


def retained_test_mask_aligned(data: Data) -> torch.Tensor:
    mask = torch.zeros(int(data.original_num_nodes), dtype=torch.bool)
    if hasattr(data, "test_mask") and data.test_mask is not None:
        mask[data.orig_n_id.cpu()] = data.test_mask.cpu()
    return mask
