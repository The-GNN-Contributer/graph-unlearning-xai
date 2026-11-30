"""config.py — Dataclass configuration for all experiment parameters."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class TrainingConfig:
    hidden_dim:       int   = 64
    dropout:          float = 0.5
    lr:               float = 5e-3
    weight_decay:     float = 5e-4
    epochs:           int   = 100
    patience:         int   = 20
    heads:            int   = 4      # GAT attention heads
    l2_anchor_lambda: float = 1e-3   # IDEA / AGU anchor regularisation
    fine_tune_epochs: int   = 30     # GNNDelete / IDEA fine-tuning
    local_epochs:     int   = 25     # GraphEraser / AGU local retraining


@dataclass
class CalibrationConfig:
    num_retrains:    int   = 3        # number of independent retrains for band estimation
    quantile:        float = 0.95     # percentile for δ / ε thresholds
    dc_tolerance:    float = 1e-8    # DC property tolerance


@dataclass
class CheckpointConfig:
    enabled:   bool = True
    root:      str  = "./checkpoints"
    overwrite: bool = False  # if False, reuse cached checkpoints when valid


@dataclass
class OfficialBackendConfig:
    enabled:         bool       = False
    strict:          bool       = True
    launcher:        str        = "conda"        # {conda, system}
    repos_dir:       str        = "./external_repos"
    artifacts_dir:   str        = "./outputs/external_artifacts"
    use_official_for: List[str] = field(default_factory=lambda: ["idea", "agu"])

    gnndelete_repo_dirname:   str = "GNNDelete"
    grapheraser_repo_dirname: str = "Graph-Unlearning"
    idea_repo_dirname:        str = "IDEA"
    agu_repo_dirname:         str = "AGU"

    env_gnndelete:   str = "xgu-gnndelete"
    env_grapheraser: str = "xgu-grapheraser"
    env_idea:        str = "xgu-idea"
    env_agu:         str = "xgu-agu"


@dataclass
class ExperimentConfig:
    # ── Core experiment axes ────────────────────────────────────────────
    dataset:     str   = "cora"
    backbone:    str   = "gcn"          # gcn | gat | graphsage
    granularity: str   = "node"         # node | edge
    method:      str   = "retrain"
    explainer:   str   = "saliency"     # saliency | ig
    seed:        int   = 1001
    forget_ratio: float = 0.05

    # ── Architecture / scope ────────────────────────────────────────────
    num_layers:       int   = 2
    scope_mode:       str   = "proposal"  # proposal | agu_corrected | fixed
    fixed_scope_hops: int   = 2
    proxy_hops:       int   = 2

    # ── Evaluation flags ────────────────────────────────────────────────
    mi_eval:          bool = True
    compare_to_retrain: bool = True
    save_artifacts:   bool = True
    debug:            bool = False

    # ── I/O ─────────────────────────────────────────────────────────────
    device:     str = "auto"
    root_dir:   str = "./data"
    output_dir: str = "./outputs"

    # ── Grid lists (populated by normalize_lists) ────────────────────────
    methods:      List[str] = field(default_factory=list)
    datasets:     List[str] = field(default_factory=list)
    backbones:    List[str] = field(default_factory=list)
    explainers:   List[str] = field(default_factory=list)
    granularities: List[str] = field(default_factory=list)
    seeds:        List[int]  = field(default_factory=list)

    # ── Sub-configs ──────────────────────────────────────────────────────
    training:    TrainingConfig     = field(default_factory=TrainingConfig)
    calibration: CalibrationConfig  = field(default_factory=CalibrationConfig)
    checkpoints: CheckpointConfig   = field(default_factory=CheckpointConfig)
    official:    OfficialBackendConfig = field(default_factory=OfficialBackendConfig)

    def normalize_lists(self) -> None:
        if not self.methods:
            self.methods = [self.method]
        if not self.datasets:
            self.datasets = [self.dataset]
        if not self.backbones:
            self.backbones = [self.backbone]
        if not self.explainers:
            self.explainers = [self.explainer]
        if not self.granularities:
            self.granularities = [self.granularity]
        if not self.seeds:
            self.seeds = [self.seed]

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
