from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json

import torch

from .config import ExperimentConfig
from .data import ForgetRequest


def _tensor_to_list(x: Optional[torch.Tensor]) -> Optional[List[Any]]:
    if x is None:
        return None
    return x.detach().cpu().tolist()


def save_request_payload(path: str | Path, cfg: ExperimentConfig, request: ForgetRequest) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "dataset": cfg.dataset,
        "backbone": cfg.backbone,
        "granularity": cfg.granularity,
        "explainer": cfg.explainer,
        "seed": int(cfg.seed),
        "forget_ratio": float(cfg.forget_ratio),
        "root_dir": str(Path(cfg.root_dir).resolve()),
        "device": cfg.device,
        "mi_eval": bool(cfg.mi_eval),
        "training": cfg.training.__dict__,
        "official": cfg.official.__dict__,
        "request": {
            "granularity": request.granularity,
            "nodes": _tensor_to_list(request.nodes),
            "edges": _tensor_to_list(request.edges),
        },
    }
    with p.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_request_payload(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_official_artifact(path: str | Path, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, p)


def load_official_artifact(path: str | Path) -> Dict[str, Any]:
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def request_from_payload(payload: Dict[str, Any]) -> ForgetRequest:
    req = payload["request"]
    nodes = req.get("nodes")
    edges = req.get("edges")
    return ForgetRequest(
        granularity=req["granularity"],
        nodes=torch.tensor(nodes, dtype=torch.long) if nodes is not None else None,
        edges=torch.tensor(edges, dtype=torch.long) if edges is not None else None,
    )


def request_from_artifact(payload: Dict[str, Any]) -> Optional[ForgetRequest]:
    req = payload.get("resolved_request")
    if not req:
        return None
    nodes = req.get("nodes")
    edges = req.get("edges")
    return ForgetRequest(
        granularity=req["granularity"],
        nodes=torch.tensor(nodes, dtype=torch.long) if nodes is not None else None,
        edges=torch.tensor(edges, dtype=torch.long) if edges is not None else None,
    )
