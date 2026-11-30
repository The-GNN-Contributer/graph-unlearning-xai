from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def load_request_payload(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_official_artifact(path: str | Path, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, p)


def request_nodes(payload: Dict[str, Any]) -> np.ndarray:
    nodes = payload["request"].get("nodes")
    return np.asarray(nodes, dtype=np.int64) if nodes is not None else np.asarray([], dtype=np.int64)


def request_edges(payload: Dict[str, Any]) -> np.ndarray:
    edges = payload["request"].get("edges")
    return np.asarray(edges, dtype=np.int64) if edges is not None else np.empty((0, 2), dtype=np.int64)


def resolved_request_payload(payload: Dict[str, Any], *, nodes: Optional[Sequence[int]] = None, edges: Optional[Sequence[Sequence[int]]] = None) -> Dict[str, Any]:
    granularity = payload["granularity"]
    return {
        "granularity": granularity,
        "nodes": list(map(int, nodes)) if nodes is not None else None,
        "edges": [list(map(int, e)) for e in edges] if edges is not None else None,
    }


def extract_logits(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    out = model(x, edge_index)
    if isinstance(out, (tuple, list)):
        # Most official GNN repos return (embeddings, logits)
        for item in reversed(out):
            if isinstance(item, torch.Tensor) and item.dim() == 2:
                out = item
                break
        else:
            raise TypeError("Could not extract logits tensor from model output tuple.")
    assert isinstance(out, torch.Tensor)
    if out.dim() != 2:
        raise ValueError(f"Expected 2D logits tensor, got shape={tuple(out.shape)}")
    return out


def _target_score(logits_or_log_probs: torch.Tensor) -> torch.Tensor:
    pred = logits_or_log_probs.argmax(dim=-1)
    # use log-softmax for stable gradients irrespective of raw logits vs log-probs
    log_probs = F.log_softmax(logits_or_log_probs, dim=-1)
    return log_probs[torch.arange(log_probs.size(0), device=log_probs.device), pred].sum()


def saliency_attr(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    x = x.detach().clone().to(device)
    x.requires_grad_(True)
    edge_index = edge_index.to(device)
    logits = extract_logits(model, x, edge_index)
    score = _target_score(logits)
    model.zero_grad(set_to_none=True)
    if x.grad is not None:
        x.grad.zero_()
    score.backward()
    return x.grad.detach().abs().sum(dim=1).cpu()


def integrated_gradients_attr(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, device: torch.device, steps: int = 32) -> torch.Tensor:
    model.eval()
    x = x.detach().clone().to(device)
    edge_index = edge_index.to(device)
    baseline = torch.zeros_like(x)
    total_grad = torch.zeros_like(x)
    alphas = torch.linspace(0.0, 1.0, steps=steps, device=device)
    for alpha in alphas:
        x_step = baseline + alpha * (x - baseline)
        x_step.requires_grad_(True)
        logits = extract_logits(model, x_step, edge_index)
        score = _target_score(logits)
        model.zero_grad(set_to_none=True)
        if x_step.grad is not None:
            x_step.grad.zero_()
        score.backward()
        total_grad += x_step.grad.detach()
    avg_grad = total_grad / float(steps)
    attr = ((x - baseline) * avg_grad).abs().sum(dim=1)
    return attr.detach().cpu()


def attribute(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, explainer: str, device: torch.device) -> torch.Tensor:
    key = explainer.lower()
    if key == "saliency":
        return saliency_attr(model, x, edge_index, device=device)
    if key in {"ig", "integrated_gradients", "integrated-gradients"}:
        return integrated_gradients_attr(model, x, edge_index, device=device)
    raise ValueError(f"Unsupported explainer: {explainer}")


def classification_metrics(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor, test_mask: torch.Tensor, device: torch.device) -> Dict[str, float]:
    model.eval()
    x = x.to(device)
    edge_index = edge_index.to(device)
    with torch.no_grad():
        logits = extract_logits(model, x, edge_index).detach().cpu()
    pred = logits.argmax(dim=-1)
    y = y.cpu()
    test_mask = test_mask.cpu().bool()
    if test_mask.sum() == 0:
        return {"accuracy": float("nan"), "macro_f1": float("nan")}
    y_true = y[test_mask].numpy()
    y_pred = pred[test_mask].numpy()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def node_mi_auc(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor, request_nodes: Sequence[int], seed: int, device: torch.device) -> float:
    members = np.asarray(list(request_nodes), dtype=np.int64)
    if members.size == 0:
        return float("nan")
    retained = np.setdiff1d(np.arange(x.size(0)), members)
    if retained.size == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    non_members = rng.choice(retained, size=min(len(members), retained.size), replace=False)
    model.eval()
    with torch.no_grad():
        logits = extract_logits(model, x.to(device), edge_index.to(device)).detach().cpu()
        log_probs = F.log_softmax(logits, dim=-1)
    y = y.cpu()
    losses = -log_probs[torch.arange(log_probs.size(0)), y]
    scores = -losses.numpy()
    labels = np.concatenate([np.ones(len(members)), np.zeros(len(non_members))])
    chosen_scores = np.concatenate([scores[members], scores[non_members]])
    return _safe_auc(labels, chosen_scores)


def edge_mi_auc_proxy(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, request_edges: Sequence[Sequence[int]], seed: int, device: torch.device) -> float:
    members = np.asarray(request_edges, dtype=np.int64)
    if members.size == 0:
        return float("nan")
    model.eval()
    with torch.no_grad():
        out = model(x.to(device), edge_index.to(device))
        if isinstance(out, (tuple, list)):
            emb = out[0].detach().cpu()
        else:
            raise ValueError("Model must return embeddings/logits tuple for edge MI proxy.")
    num_nodes = x.size(0)
    existing = {tuple(sorted((int(u), int(v)))) for u, v in edge_index.t().cpu().tolist() if int(u) != int(v)}
    rng = np.random.default_rng(seed)
    non_members = []
    seen = set(existing)
    while len(non_members) < len(members):
        u = int(rng.integers(0, num_nodes))
        v = int(rng.integers(0, num_nodes))
        if u == v:
            continue
        e = tuple(sorted((u, v)))
        if e in seen:
            continue
        seen.add(e)
        non_members.append(e)

    def score_edge(edge: Tuple[int, int]) -> float:
        u, v = edge
        return float(torch.sigmoid((emb[u] * emb[v]).sum()).item())

    member_scores = np.asarray([score_edge(tuple(map(int, e))) for e in members], dtype=float)
    non_scores = np.asarray([score_edge(e) for e in non_members], dtype=float)
    labels = np.concatenate([np.ones(len(member_scores)), np.zeros(len(non_scores))])
    scores = np.concatenate([member_scores, non_scores])
    return _safe_auc(labels, scores)


def membership_auc(model: torch.nn.Module, x: torch.Tensor, edge_index: torch.Tensor, y: torch.Tensor, granularity: str, nodes: Sequence[int], edges: Sequence[Sequence[int]], seed: int, device: torch.device) -> float:
    if granularity == "node":
        return node_mi_auc(model, x, edge_index, y, nodes, seed=seed, device=device)
    return edge_mi_auc_proxy(model, x, edge_index, edges, seed=seed, device=device)


def clone_state_dict(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore_model_from_state(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> torch.nn.Module:
    model.load_state_dict(state, strict=False)
    return model
