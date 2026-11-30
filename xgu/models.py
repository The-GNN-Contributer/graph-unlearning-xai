"""models.py — GCN, GAT, GraphSAGE backbones with training utilities."""
from __future__ import annotations

import copy
import logging
from typing import Dict, Optional

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv
except Exception as exc:
    raise ImportError("torch_geometric is required.") from exc

from .config import TrainingConfig

log = logging.getLogger(__name__)


class GCNNet(torch.nn.Module):
    """Two-layer GCN. Scope: degree-free → L hops."""
    backbone_name = "gcn"
    degree_based = False

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        return F.dropout(h, p=self.dropout, training=self.training)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.conv2(self.encode(x, edge_index), edge_index), dim=-1)


class GATNet(torch.nn.Module):
    """Two-layer GAT. Scope: degree-based → L+1 hops."""
    backbone_name = "gat"
    degree_based = True

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 heads: int = 4, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.conv1(x, edge_index))
        return F.dropout(h, p=self.dropout, training=self.training)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.conv2(self.encode(x, edge_index), edge_index), dim=-1)


class GraphSAGENet(torch.nn.Module):
    """Two-layer GraphSAGE (mean aggregator). Scope: degree-free → L hops."""
    backbone_name = "graphsage"
    degree_based = False

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim, aggr="mean")
        self.conv2 = SAGEConv(hidden_dim, out_dim, aggr="mean")
        self.dropout = dropout

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, edge_index))
        return F.dropout(h, p=self.dropout, training=self.training)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.conv2(self.encode(x, edge_index), edge_index), dim=-1)


BACKBONE_REGISTRY = {
    "gcn": GCNNet,
    "gat": GATNet,
    "graphsage": GraphSAGENet,
    "sage": GraphSAGENet,
}
BACKBONE_SCOPE = {
    "gcn":       "degree_normalised",   # K+1 hops
    "sgc":       "degree_normalised",   # K+1 hops
    "gat":       "local_norm",          # K hops  (learned attention)
    "graphsage": "local_norm",          # K hops  (mean, no global degree)
    "sage":      "local_norm",          # alias
    "gin":       "local_norm",          # K hops  (unweighted sum)
}

def create_model(backbone: str, in_dim: int, out_dim: int,
                 cfg: TrainingConfig) -> torch.nn.Module:
    key = backbone.lower()
    cls = BACKBONE_REGISTRY.get(key)
    if cls is None:
        raise ValueError(f"Unsupported backbone '{backbone}'. Choose from: {sorted(BACKBONE_REGISTRY)}")
    if key == "gat":
        return cls(in_dim, cfg.hidden_dim, out_dim, heads=cfg.heads, dropout=cfg.dropout)
    return cls(in_dim, cfg.hidden_dim, out_dim, dropout=cfg.dropout)


def clone_model(model: torch.nn.Module) -> torch.nn.Module:
    return copy.deepcopy(model)




def is_degree_normalised(backbone: str) -> bool:
    """Return True for backbones whose coefficients depend on global node degree.

    Per AGU (Ding et al. IJCAI 2025) Table 1:
      True  → GCN, SGC   (get K+1 affected hops)
      False → GAT, GraphSAGE, GIN  (get K affected hops)
    """
    key = backbone.lower()
    cat = BACKBONE_SCOPE.get(key)
    if cat is None:
        raise ValueError(f"Unknown backbone: '{backbone}'")
    return cat == "degree_normalised"

def _masked_nll(log_probs: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.sum() == 0:
        return log_probs.sum() * 0.0
    return F.nll_loss(log_probs[mask], y[mask])


def train_model(
    model: torch.nn.Module,
    data: Data,
    cfg: TrainingConfig,
    device: torch.device,
    anchor_state: Optional[Dict[str, torch.Tensor]] = None,
    anchor_lambda: Optional[float] = None,
    loss_node_mask: Optional[torch.Tensor] = None,
    epochs: Optional[int] = None,
    verbose: bool = False,
) -> torch.nn.Module:
    """Train with early stopping. Optionally anchored or locally restricted."""
    model = model.to(device)
    data = data.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    patience_cnt = 0
    max_ep = int(cfg.epochs if epochs is None else epochs)

    for ep in range(max_ep):
        model.train()
        opt.zero_grad()
        out = model(data.x, data.edge_index)

        train_mask = data.train_mask.clone()
        if loss_node_mask is not None:
            train_mask = train_mask & loss_node_mask.to(device)

        loss = _masked_nll(out, data.y, train_mask)

        if anchor_state is not None:
            lam = cfg.l2_anchor_lambda if anchor_lambda is None else anchor_lambda
            reg = torch.tensor(0.0, device=device)
            for name, param in model.named_parameters():
                reg = reg + (param - anchor_state[name].to(device)).pow(2).sum()
            loss = loss + lam * reg

        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = _masked_nll(model(data.x, data.edge_index), data.y, data.val_mask).item()

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= cfg.patience:
                if verbose:
                    log.debug("Early stop at epoch %d", ep)
                break

    model.load_state_dict(best_state)
    return model


def evaluate_node_classification(
    model: torch.nn.Module, data: Data, device: torch.device
) -> Dict[str, float]:
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        pred = model(data.x, data.edge_index).argmax(dim=-1).cpu()
    y, mask = data.y.cpu(), data.test_mask.cpu()
    if mask.sum() == 0:
        return {"accuracy": float("nan"), "macro_f1": float("nan")}
    return {
        "accuracy": float(accuracy_score(y[mask].numpy(), pred[mask].numpy())),
        "macro_f1": float(f1_score(y[mask].numpy(), pred[mask].numpy(),
                                   average="macro", zero_division=0)),
    }


def get_hidden_embeddings(
    model: torch.nn.Module, data: Data, device: torch.device
) -> torch.Tensor:
    model.eval()
    data = data.to(device)
    with torch.no_grad():
        h = model.encode(data.x, data.edge_index)
    return h.detach().cpu()
