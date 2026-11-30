"""pipeline.py — Full experiment pipeline with checkpointing and calibration.
"""
from __future__ import annotations

import copy
import itertools
import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch

from .checkpoints import (
    load_baseline, load_calibration_retrain,
    save_baseline, save_calibration_retrain,
)
from .config import ExperimentConfig
from .data import (
    ForgetRequest, load_dataset, masked_eval_graph,
    sample_forget_request, set_seed,
)
from .explainers import create_explainer
from .metrics import (
    auxiliary_metrics, correctness_from_properties, estimate_calibration_band,
)
from .mi import membership_auc
from .models import create_model, evaluate_node_classification, train_model
from .neighborhoods import (
    affected_hops, edge_set_with_original_ids, neighborhood_nodes,
)
from .unlearning import run_unlearning

log = logging.getLogger(__name__)


def _resolve_device(s: str) -> torch.device:
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(s)


def _nan_util() -> Dict[str, float]:
    return {"accuracy": float("nan"), "macro_f1": float("nan")}


def _attr_for(model, data, explainer_name: str, device: torch.device) -> torch.Tensor:
    return create_explainer(explainer_name).attribute(model, data, device).aligned_scores.cpu()


# ── Baseline (with checkpointing) ─────────────────────────────────────────────

def _build_baseline(cfg: ExperimentConfig, device: torch.device, data=None):
    if data is None:
        data = load_dataset(cfg.dataset, root=cfg.root_dir, seed=cfg.seed)
    out_dim  = int(data.y.max().item()) + 1
    model    = create_model(cfg.backbone, data.num_features, out_dim, cfg.training)
    cfg_dict = cfg.training.__dict__

    if cfg.checkpoints.enabled and not cfg.checkpoints.overwrite:
        loaded = load_baseline(
            cfg.checkpoints.root, cfg.dataset, cfg.backbone, cfg.seed, model, cfg_dict,
        )
        if loaded is not None:
            util = evaluate_node_classification(loaded, data, device)
            return loaded, data, util

    model = train_model(model, data, cfg.training, device=device)
    util  = evaluate_node_classification(model, data, device)

    if cfg.checkpoints.enabled:
        save_baseline(
            cfg.checkpoints.root, cfg.dataset, cfg.backbone, cfg.seed, model, cfg_dict,
        )
    return model, data, util


# ── Calibration retrains (with checkpointing) ─────────────────────────────────

def _get_calibration_retrains(
    cfg, baseline_model, original_data, request, explainer_name, device, n,
) -> List[torch.Tensor]:
    attrs = []
    for i in range(n):
        seed_i = cfg.seed + 1000 + i

        if cfg.checkpoints.enabled and not cfg.checkpoints.overwrite:
            ckpt_model = create_model(
                cfg.backbone, original_data.num_features,
                int(original_data.y.max().item()) + 1, cfg.training,
            )
            result = load_calibration_retrain(
                cfg.checkpoints.root, cfg.dataset, cfg.backbone, cfg.seed, i, ckpt_model,
            )
            if result is not None:
                _, attr = result
                attrs.append(attr)
                continue

        set_seed(seed_i)
        retrain_cfg      = copy.deepcopy(cfg)
        retrain_cfg.seed = seed_i
        gold = run_unlearning(
            "retrain", retrain_cfg, baseline_model, original_data, request, device,
        )
        attr = _attr_for(gold.model, gold.data, explainer_name, device)
        attrs.append(attr)

        if cfg.checkpoints.enabled:
            save_calibration_retrain(
                cfg.checkpoints.root, cfg.dataset, cfg.backbone, cfg.seed, i,
                gold.model, attr,
            )
    return attrs


# ── Single experiment ──────────────────────────────────────────────────────────

def run_single_experiment(cfg: ExperimentConfig) -> Dict:
    cfg.normalize_lists()
    device = _resolve_device(cfg.device)
    set_seed(cfg.seed)

    wants_official = (
        cfg.official.enabled
        and cfg.method.lower() != "retrain"
        and cfg.method.lower() in {m.lower() for m in cfg.official.use_official_for}
    )

    # ── Always build baseline first ────────────────────────────────────
    # This fixes the fallback bug: if official mode fails, the proxy needs
    # baseline_model. We build it unconditionally and cache via checkpoints.
    original_data = load_dataset(cfg.dataset, root=cfg.root_dir, seed=cfg.seed)
    baseline_model, original_data, baseline_util = _build_baseline(
        cfg, device, data=original_data,
    )
    request  = sample_forget_request(original_data, cfg.granularity,
                                     cfg.forget_ratio, cfg.seed)
    pre_attr = _attr_for(baseline_model, original_data, cfg.explainer, device)

    # ── Run unlearning (official or proxy) ─────────────────────────────
    candidate = run_unlearning(
        cfg.method, cfg, baseline_model, original_data, request, device,
    )
    request = candidate.resolved_request or request

    # If official backend provided pre_attr / baseline_util, use those
    if candidate.pre_attr is not None:
        pre_attr = candidate.pre_attr.cpu()
    if candidate.baseline_util is not None:
        baseline_util = candidate.baseline_util

    # ── Architecturally-correct neighbourhood scope ─────────────────────
    scope_hops  = affected_hops(cfg.backbone, cfg.num_layers,
                                cfg.scope_mode, cfg.fixed_scope_hops)
    scope_nodes = neighborhood_nodes(original_data, request, hops=scope_hops)
    proxy_nodes = neighborhood_nodes(original_data, request, hops=cfg.proxy_hops)
    pre_edges   = edge_set_with_original_ids(original_data, restrict_to_nodes=proxy_nodes)

    # ── Gold standard retrain ───────────────────────────────────────────
    gold         = run_unlearning("retrain", cfg, baseline_model, original_data,
                                  request, device)
    retrain_attr = _attr_for(gold.model, gold.data, cfg.explainer, device)
    retrain_util = evaluate_node_classification(gold.model, gold.data, device)

    # ── Calibration band ────────────────────────────────────────────────
    calib_attrs = _get_calibration_retrains(
        cfg, baseline_model, original_data, request,
        cfg.explainer, device, cfg.calibration.num_retrains,
    )
    band = estimate_calibration_band(
        reference_attr=retrain_attr,
        retrain_attrs=calib_attrs,
        neighborhood_nodes=scope_nodes,
        calibration_quantile=cfg.calibration.quantile,
        dc_tolerance=cfg.calibration.dc_tolerance,
    )

    # ── Post-unlearning attribution ─────────────────────────────────────
    if candidate.post_attr is not None:
        post_attr = candidate.post_attr.cpu()
    else:
        assert candidate.model is not None
        post_attr = _attr_for(candidate.model, candidate.data, cfg.explainer, device)

    post_edges = edge_set_with_original_ids(candidate.data, restrict_to_nodes=proxy_nodes)
    post_util  = (
        candidate.post_util if candidate.post_util is not None
        else evaluate_node_classification(candidate.model, candidate.data, device)
        if candidate.model is not None else _nan_util()
    )

    # ── Correctness check ───────────────────────────────────────────────
    correctness = correctness_from_properties(
        pre_attr=pre_attr, post_attr=post_attr, retrain_attr=retrain_attr,
        request=request, neighborhood_nodes=scope_nodes, band=band,
    )
    aux = auxiliary_metrics(
        pre_attr=pre_attr, post_attr=post_attr, retrain_attr=retrain_attr,
        request=request, neighborhood_nodes=scope_nodes,
        pre_edges=pre_edges, post_edges=post_edges,
    )

    # ── Membership inference ────────────────────────────────────────────
    mi_pre, mi_post = float("nan"), float("nan")
    if cfg.mi_eval:
        if (candidate.mi_pre is not None and candidate.mi_post is not None
                and not (pd.isna(candidate.mi_pre) or pd.isna(candidate.mi_post))):
            mi_pre, mi_post = float(candidate.mi_pre), float(candidate.mi_post)
        elif candidate.model is not None:
            eval_g = masked_eval_graph(original_data, request)
            try:
                mi_pre  = membership_auc(baseline_model, eval_g, request,
                                         seed=cfg.seed, device=device)
                mi_post = membership_auc(candidate.model, eval_g, request,
                                         seed=cfg.seed, device=device)
            except Exception:
                pass

    row: Dict = {
        "dataset": cfg.dataset, "backbone": cfg.backbone,
        "granularity": cfg.granularity, "method": cfg.method,
        "method_impl": candidate.impl_label, "explainer": cfg.explainer,
        "seed": cfg.seed, "forget_ratio": cfg.forget_ratio,
        "scope_mode": cfg.scope_mode, "scope_hops": scope_hops,
        "proxy_hops": cfg.proxy_hops,
        "request_size": (len(request.request_ids()) if cfg.granularity == "node"
                         else request.edges.size(0)),
        "dc_value": correctness.dc_value, "rs_value": correctness.rs_value,
        "ece": correctness.ece,
        "dc_pass": int(correctness.dc_pass), "rs_pass": int(correctness.rs_pass),
        "rc_pass": int(correctness.rc_pass),
        "all_pass": int(correctness.dc_pass and correctness.rs_pass and correctness.rc_pass),
        "delta_threshold": band.delta, "epsilon_threshold": band.epsilon,
        "dc_tolerance": band.dc_tolerance,
        "baseline_accuracy": baseline_util["accuracy"],
        "baseline_macro_f1": baseline_util["macro_f1"],
        "retrain_accuracy":  retrain_util["accuracy"],
        "retrain_macro_f1":  retrain_util["macro_f1"],
        "post_accuracy":     post_util["accuracy"],
        "post_macro_f1":     post_util["macro_f1"],
        "mi_auc_pre":  mi_pre, "mi_auc_post": mi_post,
        "runtime_sec": candidate.runtime_sec,
        "notes": candidate.notes,
    }
    row.update(aux)
    return row


# ── Grid runner ───────────────────────────────────────────────────────────────

def _iter_grid(cfg: ExperimentConfig):
    cfg.normalize_lists()
    for dataset, backbone, granularity, explainer, method, seed in itertools.product(
        cfg.datasets, cfg.backbones, cfg.granularities,
        cfg.explainers, cfg.methods, cfg.seeds,
    ):
        local = copy.deepcopy(cfg)
        local.dataset     = dataset
        local.backbone    = backbone
        local.granularity = granularity
        local.explainer   = explainer
        local.method      = method
        local.seed        = seed
        local.normalize_lists()
        yield local


def run_grid(cfg: ExperimentConfig) -> pd.DataFrame:
    rows: List[Dict] = []
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = list(_iter_grid(cfg))
    log.info("Running experiment grid: %d cells", len(grid))

    for i, local_cfg in enumerate(grid):
        log.info("[%d/%d] %s/%s/%s/%s/seed=%d",
                 i + 1, len(grid), local_cfg.dataset, local_cfg.backbone,
                 local_cfg.granularity, local_cfg.method, local_cfg.seed)
        try:
            row = run_single_experiment(local_cfg)
        except Exception as exc:
            log.error("Cell failed: %s — skipping. Error: %s", local_cfg.method, exc)
            continue
        rows.append(row)
        pd.DataFrame(rows).to_csv(out_dir / "results.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)

    if not df.empty:
        summary = (
            df.groupby(
                ["dataset", "backbone", "granularity", "explainer", "method"],
                dropna=False,
            ).agg(
                ece_mean      = ("ece",           "mean"),
                ece_std       = ("ece",           "std"),
                dc_pass_rate  = ("dc_pass",       "mean"),
                rs_pass_rate  = ("rs_pass",       "mean"),
                rc_pass_rate  = ("rc_pass",       "mean"),
                all_pass_rate = ("all_pass",      "mean"),
                mi_post_mean  = ("mi_auc_post",   "mean"),
                post_f1_mean  = ("post_macro_f1", "mean"),
                runtime_mean  = ("runtime_sec",   "mean"),
            ).reset_index()
        )
        summary.to_csv(out_dir / "summary.csv", index=False)

    cfg.save_json(out_dir / "config.json")
    return df
