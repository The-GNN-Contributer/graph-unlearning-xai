#!/usr/bin/env python
"""plot_results.py — Generate all figures.

Figures produced
----------------
Fig 1  ECE vs MI-AUC scatter (Proposition 1 empirical demonstration)
Fig 2  ECE by method × backbone heatmap (main result table visual)
Fig 3  RC/RS/DC pass-rate bar chart per method
Fig 4  Scope mode ablation (A1): ECE under fixed vs. proposal vs. agu_corrected
Fig 5  Forget-ratio sensitivity (A2): ECE vs. ratio
Fig 6  Explainer consistency (A3): saliency vs. IG scatter
Fig 7  Node vs. edge granularity ECE comparison (A7)
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")

METHOD_ORDER  = ["retrain", "grapheraser", "gnndelete", "idea", "agu"]
METHOD_LABELS = {
    "retrain":     "Retrain",
    "grapheraser": "GraphEraser",
    "gnndelete":   "GNNDelete",
    "idea":        "IDEA",
    "agu":         "AGU",
}
BACKBONE_ORDER  = ["gcn", "gat", "graphsage"]
BACKBONE_LABELS = {"gcn": "GCN", "gat": "GAT", "graphsage": "GraphSAGE"}

PALETTE = {
    "retrain":     "#2196F3",
    "grapheraser": "#FF9800",
    "gnndelete":   "#4CAF50",
    "idea":        "#9C27B0",
    "agu":         "#F44336",
}

DATASET_LABELS = {
    "cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed",
    "cs": "Co-CS", "physics": "Co-Phys",
    "computers": "Amazon-C", "photo": "Amazon-P",
}


def _load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["method"]   = df["method"].str.lower().str.strip()
    df["backbone"] = df["backbone"].str.lower().str.strip()
    df["explainer"]= df["explainer"].str.lower().str.strip()
    df["dataset"]  = df["dataset"].str.lower().str.strip()
    return df


def _save(fig: plt.Figure, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved → %s", p)


# ── Figure 1: ECE vs MI-AUC scatter (Proposition 1) ──────────────────────────

def fig_ece_vs_mi(df: pd.DataFrame, out: Path) -> None:
    sub = df[df["explainer"] == "saliency"].copy()
    sub = sub[sub["method"] != "retrain"]

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for method, grp in sub.groupby("method"):
        ax.scatter(
            grp["mi_auc_post"], grp["ece"],
            label=METHOD_LABELS.get(method, method),
            color=PALETTE.get(method, "grey"),
            alpha=0.7, s=40, edgecolors="none",
        )

    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.8, label="MI-AUC = 0.5")
    ax.set_xlabel("Post-unlearning MI-AUC", fontsize=11)
    ax.set_ylabel("Explanation Calibration Error (ECE)", fontsize=11)
    ax.set_title("ECE vs MI-AUC — methods with MI-AUC ≈ 0.5 span wide ECE range\n"
                 "(Empirical evidence for Proposition 1)", fontsize=10)
    ax.legend(fontsize=9, framealpha=0.9)
    ax.xaxis.set_minor_locator(mticker.AutoMinorLocator())
    fig.tight_layout()
    _save(fig, out, "fig1_ece_vs_mi_auc.pdf")


# ── Figure 2: ECE heatmap (method × backbone) ─────────────────────────────────

def fig_ece_heatmap(df: pd.DataFrame, out: Path) -> None:
    sub = df[(df["granularity"] == "node") & (df["explainer"] == "saliency")].copy()
    pivot = (
        sub.groupby(["method", "backbone"])["ece"]
        .mean().unstack("backbone")
    )
    pivot = pivot.reindex(
        index=[m for m in METHOD_ORDER if m in pivot.index],
        columns=[b for b in BACKBONE_ORDER if b in pivot.columns],
    )
    pivot.index   = [METHOD_LABELS.get(m, m)   for m in pivot.index]
    pivot.columns = [BACKBONE_LABELS.get(b, b)  for b in pivot.columns]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8,
                        color="black" if val < pivot.values.max() * 0.6 else "white")
    plt.colorbar(im, ax=ax, label="Mean ECE")
    ax.set_title("ECE by method and backbone (node unlearning, saliency)", fontsize=10)
    fig.tight_layout()
    _save(fig, out, "fig2_ece_heatmap.pdf")


# ── Figure 3: Pass-rate bar chart ─────────────────────────────────────────────

def fig_pass_rates(df: pd.DataFrame, out: Path) -> None:
    sub = df[(df["granularity"] == "node") & (df["explainer"] == "saliency")].copy()
    agg = (
        sub.groupby("method")[["dc_pass", "rs_pass", "rc_pass"]]
        .mean().reindex([m for m in METHOD_ORDER if m in sub["method"].unique()])
    )
    agg.index = [METHOD_LABELS.get(m, m) for m in agg.index]

    x   = np.arange(len(agg))
    w   = 0.25
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x - w,   agg["dc_pass"], w, label="DC (Property 1)", color="#2196F3")
    ax.bar(x,       agg["rs_pass"], w, label="RS (Property 2)", color="#4CAF50")
    ax.bar(x + w,   agg["rc_pass"], w, label="RC (Property 3 / ECE)", color="#F44336")
    ax.set_xticks(x)
    ax.set_xticklabels(agg.index, fontsize=10)
    ax.set_ylabel("Pass rate (fraction of runs)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title("Property pass rates by method — node unlearning, saliency", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, out, "fig3_pass_rates.pdf")


# ── Figure 4: Scope mode ablation ─────────────────────────────────────────────

def fig_scope_ablation(ablation_root: Path, out: Path) -> None:
    files = {
        "Fixed":   ablation_root / "A1_scope_fixed"    / "summary.csv",
        "Proposal (ours)":ablation_root / "A1_scope_proposal" / "summary.csv",
        "AGU corrected":  ablation_root / "A1_scope_agu_corrected" / "summary.csv",
    }
    records = []
    for label, fp in files.items():
        if fp.exists():
            tmp = pd.read_csv(fp)
            tmp["scope_label"] = label
            records.append(tmp)
    if not records:
        log.warning("A1 ablation files not found — skipping Fig 4")
        return
    combined = pd.concat(records, ignore_index=True)
    sub = combined[combined["method"] != "retrain"]

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, grp in sub.groupby("scope_label"):
        vals = grp.groupby("method")["ece_mean"].mean()
        vals = vals.reindex([m for m in METHOD_ORDER if m in vals.index])
        ax.plot(
            [METHOD_LABELS.get(m, m) for m in vals.index],
            vals.values,
            marker="o", label=label, linewidth=1.8,
        )
    ax.set_ylabel("Mean ECE", fontsize=11)
    ax.set_title("Scope mode ablation (A1): ECE under different neighbourhood rules", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, out, "fig4_scope_ablation.pdf")


# ── Figure 5: Forget-ratio sensitivity ────────────────────────────────────────

def fig_forget_ratio(ablation_root: Path, out: Path) -> None:
    ratios  = ["0.01", "0.05", "0.10", "0.20"]
    records = []
    for r in ratios:
        fp = ablation_root / f"A2_ratio_{r}" / "summary.csv"
        if fp.exists():
            tmp = pd.read_csv(fp)
            tmp["ratio"] = float(r)
            records.append(tmp)
    if not records:
        log.warning("A2 ablation files not found — skipping Fig 5")
        return
    df = pd.concat(records, ignore_index=True)
    sub = df[df["method"] != "retrain"]

    fig, ax = plt.subplots(figsize=(6, 4))
    for method, grp in sub.groupby("method"):
        agg = grp.groupby("ratio")["ece_mean"].mean().sort_index()
        ax.plot(agg.index * 100, agg.values,
                marker="o", label=METHOD_LABELS.get(method, method),
                color=PALETTE.get(method, "grey"), linewidth=1.8)
    ax.set_xlabel("Forget ratio (%)", fontsize=11)
    ax.set_ylabel("Mean ECE", fontsize=11)
    ax.set_title("Forget-ratio sensitivity (A2)", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, out, "fig5_forget_ratio_sensitivity.pdf")


# ── Figure 6: Explainer consistency scatter ───────────────────────────────────

def fig_explainer_consistency(ablation_root: Path, out: Path) -> None:
    fp = ablation_root / "A3_explainer_consistency" / "results.csv"
    if not fp.exists():
        log.warning("A3 results not found — skipping Fig 6")
        return
    df  = _load(fp)
    sal = df[df["explainer"] == "saliency"][["dataset","backbone","method","seed","granularity","ece"]].rename(columns={"ece":"ece_sal"})
    ig  = df[df["explainer"] == "ig"][["dataset","backbone","method","seed","granularity","ece"]].rename(columns={"ece":"ece_ig"})
    merged = sal.merge(ig, on=["dataset","backbone","method","seed","granularity"])

    fig, ax = plt.subplots(figsize=(5, 5))
    for method, grp in merged.groupby("method"):
        ax.scatter(grp["ece_sal"], grp["ece_ig"],
                   label=METHOD_LABELS.get(method, method),
                   color=PALETTE.get(method, "grey"), alpha=0.7, s=30)
    lim = max(merged["ece_sal"].max(), merged["ece_ig"].max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, label="y = x")
    ax.set_xlabel("ECE (saliency)", fontsize=11)
    ax.set_ylabel("ECE (Integrated Gradients)", fontsize=11)
    ax.set_title("Explainer consistency (A3): saliency vs. IG", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, out, "fig6_explainer_consistency.pdf")


# ── Figure 7: Node vs. edge granularity ───────────────────────────────────────

def fig_granularity(ablation_root: Path, out: Path) -> None:
    fp = ablation_root / "A7_granularity" / "summary.csv"
    if not fp.exists():
        log.warning("A7 results not found — skipping Fig 7")
        return
    df  = pd.read_csv(fp)
    df["method"] = df["method"].str.lower()
    sub = df[df["method"] != "retrain"]
    # groupby+mean collapses multiple rows per method (e.g. multiple datasets/backbones)
    node = sub[sub["granularity"] == "node"].groupby("method")["ece_mean"].mean()
    edge = sub[sub["granularity"] == "edge"].groupby("method")["ece_mean"].mean()
    methods = [m for m in METHOD_ORDER if m in node.index and m in edge.index]
    
    x = np.arange(len(methods))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w/2, [node[m] for m in methods], w, label="Node unlearning", color="#2196F3")
    ax.bar(x + w/2, [edge[m] for m in methods], w, label="Edge unlearning", color="#FF9800")
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], fontsize=10)
    ax.set_ylabel("Mean ECE", fontsize=11)
    ax.set_title("Node vs. edge unlearning ECE (A7)", fontsize=10)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, out, "fig7_granularity.pdf")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(
        description="Generate all paper figures",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--results-csv",    default="./outputs/main_v4/results.csv")
    p.add_argument("--ablation-root",  default="./outputs/ablations")
    p.add_argument("--output-dir",     default="./outputs/figures")
    args = p.parse_args()

    out            = Path(args.output_dir)
    ablation_root  = Path(args.ablation_root)

    if Path(args.results_csv).exists():
        df = _load(args.results_csv)
        fig_ece_vs_mi(df, out)
        fig_ece_heatmap(df, out)
        fig_pass_rates(df, out)
    else:
        log.warning("Main results CSV not found at %s — skipping Figs 1-3", args.results_csv)

    fig_scope_ablation(ablation_root, out)
    fig_forget_ratio(ablation_root, out)
    fig_explainer_consistency(ablation_root, out)
    fig_granularity(ablation_root, out)

    log.info("All figures saved to %s", out.resolve())


if __name__ == "__main__":
    main()
