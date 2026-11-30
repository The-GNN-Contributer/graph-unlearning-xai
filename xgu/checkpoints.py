"""
checkpoints.py — Checkpoint manager for baseline models and unlearning results.

"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch

log = logging.getLogger(__name__)


def _cfg_hash(cfg_dict: Dict[str, Any]) -> str:
    """Short hash of relevant training hyperparameters for cache invalidation."""
    relevant = {
        k: cfg_dict.get(k)
        for k in ["hidden_dim", "dropout", "lr", "weight_decay", "epochs",
                  "patience", "heads"]
    }
    raw = json.dumps(relevant, sort_keys=True).encode()
    return hashlib.md5(raw).hexdigest()[:8]


def _ckpt_dir(root: str | Path, dataset: str, backbone: str, seed: int) -> Path:
    return Path(root) / dataset / backbone / str(seed)


def save_baseline(
    root: str | Path,
    dataset: str,
    backbone: str,
    seed: int,
    model: torch.nn.Module,
    cfg_dict: Dict[str, Any],
) -> Path:
    d = _ckpt_dir(root, dataset, backbone, seed)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "baseline.pt"
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "cfg_hash":   _cfg_hash(cfg_dict),
        "cfg":        cfg_dict,
    }, path)
    log.debug("Saved baseline checkpoint → %s", path)
    return path


def load_baseline(
    root: str | Path,
    dataset: str,
    backbone: str,
    seed: int,
    model: torch.nn.Module,
    cfg_dict: Dict[str, Any],
) -> Optional[torch.nn.Module]:
    """Return model with loaded weights if a valid checkpoint exists, else None."""
    path = _ckpt_dir(root, dataset, backbone, seed) / "baseline.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("cfg_hash") != _cfg_hash(cfg_dict):
        log.warning("Baseline checkpoint found but cfg hash mismatch — ignoring.")
        return None
    model.load_state_dict(ckpt["state_dict"])
    log.info("Loaded baseline checkpoint ← %s", path)
    return model


def save_unlearning(
    root: str | Path,
    dataset: str,
    backbone: str,
    seed: int,
    method: str,
    granularity: str,
    model: torch.nn.Module,
    meta: Dict[str, Any],
) -> Path:
    d = _ckpt_dir(root, dataset, backbone, seed)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{method}_{granularity}.pt"
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "meta": meta,
    }, path)
    log.debug("Saved unlearning checkpoint → %s", path)
    return path


def load_unlearning(
    root: str | Path,
    dataset: str,
    backbone: str,
    seed: int,
    method: str,
    granularity: str,
    model: torch.nn.Module,
) -> Optional[torch.nn.Module]:
    path = _ckpt_dir(root, dataset, backbone, seed) / f"{method}_{granularity}.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    log.info("Loaded unlearning checkpoint (%s/%s) ← %s", method, granularity, path)
    return model


def save_calibration_retrain(
    root: str | Path,
    dataset: str,
    backbone: str,
    seed: int,
    index: int,
    model: torch.nn.Module,
    attr: torch.Tensor,
) -> Path:
    d = _ckpt_dir(root, dataset, backbone, seed)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"retrain_calib_{index}.pt"
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "attr": attr.cpu(),
    }, path)
    log.debug("Saved calibration retrain %d → %s", index, path)
    return path


def load_calibration_retrain(
    root: str | Path,
    dataset: str,
    backbone: str,
    seed: int,
    index: int,
    model: torch.nn.Module,
) -> Optional[tuple]:
    """Returns (model, attr) tuple or None if checkpoint not found."""
    path = _ckpt_dir(root, dataset, backbone, seed) / f"retrain_calib_{index}.pt"
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    return model, ckpt["attr"]


def list_checkpoints(root: str | Path) -> Dict[str, Any]:
    """Enumerate all saved checkpoints under root for inspection."""
    root = Path(root)
    result: Dict[str, Any] = {}
    for pt in sorted(root.rglob("*.pt")):
        rel = str(pt.relative_to(root))
        result[rel] = pt.stat().st_size
    return result
