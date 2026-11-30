#!/usr/bin/env python
"""run_experiment.py — Main experiment runner for the paper."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from xgu.config import (
    CalibrationConfig, CheckpointConfig, ExperimentConfig,
    OfficialBackendConfig, TrainingConfig,
)
from xgu.pipeline import run_grid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def _csv(value: str) -> list[str]:
    return [x.strip() for x in value.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Retrain-grounded XAI verification for GNN unlearning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Experiment axes ───────────────────────────────────────────────────
    p.add_argument("--datasets",      default="cora",
                   help="cora,citeseer,pubmed,cs,physics,computers,photo")
    p.add_argument("--backbones",     default="gcn",
                   help="gcn,gat,graphsage")
    p.add_argument("--granularities", default="node",
                   help="node,edge")
    p.add_argument("--methods",       default="retrain",
                   help="retrain,grapheraser,gnndelete,idea,agu")
    p.add_argument("--explainers",    default="saliency",
                   help="saliency,ig,ixg")
    p.add_argument("--seeds",         default="1001",
                   help="Comma-separated integer seeds, e.g. 1001,1002,1003")
    p.add_argument("--forget-ratio",  type=float, default=0.05,
                   help="Fraction of nodes/edges to forget")

    # ── Architecture / scope ──────────────────────────────────────────────
    p.add_argument("--num-layers",       type=int, default=2)
    p.add_argument("--proxy-hops",       type=int, default=2)
    p.add_argument("--scope-mode",       default="proposal",
                   choices=["proposal", "agu_corrected", "fixed"])
    p.add_argument("--fixed-scope-hops", type=int, default=2)

    # ── Training hyperparameters ──────────────────────────────────────────
    p.add_argument("--epochs",           type=int,   default=100)
    p.add_argument("--fine-tune-epochs", type=int,   default=30)
    p.add_argument("--local-epochs",     type=int,   default=25)
    p.add_argument("--hidden-dim",       type=int,   default=64)
    p.add_argument("--heads",            type=int,   default=4)
    p.add_argument("--lr",               type=float, default=5e-3)
    p.add_argument("--weight-decay",     type=float, default=5e-4)
    p.add_argument("--dropout",          type=float, default=0.5)
    p.add_argument("--patience",         type=int,   default=20)
    p.add_argument("--l2-anchor-lambda", type=float, default=1e-3)

    # ── Calibration ───────────────────────────────────────────────────────
    p.add_argument("--calibration-retrains", type=int,   default=3)
    p.add_argument("--calibration-quantile", type=float, default=0.95)
    p.add_argument("--dc-tolerance",         type=float, default=1e-8)

    # ── Checkpoints ───────────────────────────────────────────────────────
    p.add_argument("--checkpoint-dir",   default="./checkpoints")
    p.add_argument("--no-checkpoints",   action="store_true",
                   help="Disable checkpoint caching")
    p.add_argument("--overwrite-checkpoints", action="store_true",
                   help="Re-train and overwrite existing checkpoints")

    # ── Evaluation ────────────────────────────────────────────────────────
    p.add_argument("--no-mi",  action="store_true", help="Skip MI-AUC computation")
    p.add_argument("--device", default="auto")

    # ── I/O ───────────────────────────────────────────────────────────────
    p.add_argument("--root-dir",    default="./data")
    p.add_argument("--output-dir",  default="./outputs/run")
    p.add_argument("--debug",       action="store_true")

    # ── Official backends ─────────────────────────────────────────────────
    p.add_argument("--official",              action="store_true")
    p.add_argument("--official-strict",       action="store_true")
    p.add_argument("--official-launcher",     default="conda",
                   choices=["conda", "system"])
    p.add_argument("--official-repos-dir",    default="./external_repos")
    p.add_argument("--official-artifacts-dir",default="./outputs/external_artifacts")
    p.add_argument("--official-use-for",      default="idea,agu")
    p.add_argument("--env-gnndelete",         default="xgu-gnndelete")
    p.add_argument("--env-grapheraser",       default="xgu-grapheraser")
    p.add_argument("--env-idea",              default="xgu-idea")
    p.add_argument("--env-agu",               default="xgu-agu")

    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)

    cfg = ExperimentConfig(
        datasets      = _csv(args.datasets),
        backbones     = _csv(args.backbones),
        granularities = _csv(args.granularities),
        methods       = _csv(args.methods),
        explainers    = _csv(args.explainers),
        seeds         = [int(x) for x in _csv(args.seeds)],
        forget_ratio  = args.forget_ratio,
        num_layers    = args.num_layers,
        proxy_hops    = args.proxy_hops,
        scope_mode    = args.scope_mode,
        fixed_scope_hops = args.fixed_scope_hops,
        device        = args.device,
        root_dir      = args.root_dir,
        output_dir    = args.output_dir,
        mi_eval       = not args.no_mi,
        debug         = args.debug,
        training = TrainingConfig(
            hidden_dim       = args.hidden_dim,
            heads            = args.heads,
            lr               = args.lr,
            weight_decay     = args.weight_decay,
            dropout          = args.dropout,
            epochs           = args.epochs,
            patience         = args.patience,
            fine_tune_epochs = args.fine_tune_epochs,
            local_epochs     = args.local_epochs,
            l2_anchor_lambda = args.l2_anchor_lambda,
        ),
        calibration = CalibrationConfig(
            num_retrains = args.calibration_retrains,
            quantile     = args.calibration_quantile,
            dc_tolerance = args.dc_tolerance,
        ),
        checkpoints = CheckpointConfig(
            enabled   = not args.no_checkpoints,
            root      = args.checkpoint_dir,
            overwrite = args.overwrite_checkpoints,
        ),
        official = OfficialBackendConfig(
            enabled          = args.official,
            strict           = args.official_strict,
            launcher         = args.official_launcher,
            repos_dir        = args.official_repos_dir,
            artifacts_dir    = args.official_artifacts_dir,
            use_official_for = _csv(args.official_use_for),
            env_gnndelete    = args.env_gnndelete,
            env_grapheraser  = args.env_grapheraser,
            env_idea         = args.env_idea,
            env_agu          = args.env_agu,
        ),
    )

    df = run_grid(cfg)
    print("\n" + df.to_string(index=False))
    print(f"\nResults saved to: {Path(cfg.output_dir).resolve()}")


if __name__ == "__main__":
    main()
