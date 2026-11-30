#!/usr/bin/env python
"""run_ablations.py 

Ablation schedule
-----------------
A1  Scope mode comparison      fixed vs. proposal vs. agu_corrected
A2  Forget-ratio sensitivity   1%, 5%, 10%, 20% node deletion
A3  Explainer consistency      saliency vs. IG — same methods/datasets
A4  Backbone scope rule        GCN (L hops) vs. GAT (L+1 hops) vs. GraphSAGE (L hops)
A5  Calibration quantile       0.90, 0.95, 0.99 for δ/ε thresholds
A6  Calibration retrains       1, 3, 5 retrains for band estimation
A7  Edge vs. node granularity  paired comparison same method / dataset / backbone

Each ablation writes its own output directory so results are cleanly separated.
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_experiment.py"

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger(__name__)

# ── Shared defaults ────────────────────────────────────────────────────────────
DATASETS   = "cora,citeseer,pubmed,cs,physics"
BACKBONES  = "gcn,gat,graphsage"
METHODS    = "retrain,gnndelete,grapheraser,idea,agu"
SEEDS      = "1001,1002,1003"
#BASE_CKPT  = "./checkpoints"
BASE_CKPT  = "./checkpoints_corrected1"
BASE_DATA  = "./data"


def run(cmd: list[str], label: str) -> None:
    log.info("=== Starting ablation: %s ===", label)
    log.info("Command: %s", " ".join(cmd))
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        log.error("Ablation '%s' exited with code %d", label, result.returncode)
    else:
        log.info("=== Finished ablation: %s ===", label)


def base_cmd(output_dir: str, extra: list[str] | None = None) -> list[str]:
    cmd = [
        sys.executable, str(RUNNER),
        "--datasets",      DATASETS,
        "--backbones",     BACKBONES,
        "--methods",       METHODS,
        "--seeds",         SEEDS,
        "--checkpoint-dir", BASE_CKPT,
        "--root-dir",      BASE_DATA,
        "--output-dir",    output_dir,
    ]
    if extra:
        cmd.extend(extra)
    return cmd


def main() -> None:
    p = argparse.ArgumentParser(
        description="Run all ablations for the paper",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--output-root",  default="./outputs/ablations")
    p.add_argument("--ablations",    default="all",
                   help="Comma-separated: A1,A2,A3,A4,A5,A6,A7 or 'all'")
    p.add_argument("--dry-run",      action="store_true",
                   help="Print commands without executing them")
    args = p.parse_args()

    root    = Path(args.output_root)
    run_fn  = (lambda cmd, label: log.info("[DRY RUN] %s", " ".join(cmd))) \
              if args.dry_run else run

    sel = args.ablations.lower()
    all_ablations = sel == "all"
    chosen = set() if all_ablations else {x.strip().upper() for x in sel.split(",")}

    def want(tag: str) -> bool:
        return all_ablations or tag.upper() in chosen

    # ── A1: Scope mode comparison ──────────────────────────────────────────
    if want("A1"):
        for mode in ["fixed", "proposal", "agu_corrected"]:
            run_fn(base_cmd(
                str(root / f"A1_scope_{mode}"),
                ["--granularities", "node", "--explainers", "ig,ixg",
                 "--scope-mode", mode]
            ), f"A1 scope={mode}")

    # ── A2: Forget-ratio sensitivity ───────────────────────────────────────
    if want("A2"):
        for ratio in ["0.01", "0.05", "0.10", "0.20"]:
            run_fn(base_cmd(
                str(root / f"A2_ratio_{ratio}"),
                ["--granularities", "node", "--explainers", "saliency,ig,ixg",
                 "--forget-ratio", ratio]
            ), f"A2 ratio={ratio}")

    # ── A3: Explainer consistency ──────────────────────────────────────────
    if want("A3"):
        run_fn(base_cmd(
            str(root / "A3_explainer_consistency"),
            ["--granularities", "node,edge", "--explainers", "saliency,ig,ixg"]
        ), "A3 explainer consistency")

    # ── A4: Backbone scope rule ────────────────────────────────────────────
    if want("A4"):
        # proposal mode (our rule) vs. fixed-2 
        for scope in ["proposal", "fixed"]:
            run_fn(base_cmd(
                str(root / f"A4_backbone_scope_{scope}"),
                ["--granularities", "node", "--explainers", "ig,ixg",
                 "--scope-mode", scope]
            ), f"A4 backbone scope={scope}")

    # ── A5: Calibration quantile ───────────────────────────────────────────
    if want("A5"):
        for q in ["0.90", "0.95", "0.99"]:
            run_fn(base_cmd(
                str(root / f"A5_quantile_{q}"),
                ["--granularities", "node", "--explainers", "saliency",
                 "--calibration-quantile", q]
            ), f"A5 quantile={q}")

    # ── A6: Calibration retrains ───────────────────────────────────────────
    if want("A6"):
        for n in ["1", "3", "5"]:
            run_fn(base_cmd(
                str(root / f"A6_calib_retrains_{n}"),
                ["--granularities", "node", "--explainers", "saliency",
                 "--calibration-retrains", n]
            ), f"A6 calib_retrains={n}")

    # ── A7: Edge vs. node granularity ─────────────────────────────────────
    if want("A7"):
        run_fn(base_cmd(
            str(root / "A7_granularity"),
            ["--granularities", "node,edge", "--explainers", "saliency"]
        ), "A7 node vs edge")

    log.info("All requested ablations submitted.")


if __name__ == "__main__":
    main()
