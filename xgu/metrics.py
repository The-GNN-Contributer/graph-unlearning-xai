"""metrics.py """
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Sequence, Tuple

import numpy as np
import torch

from .data import ForgetRequest
from .neighborhoods import outside_neighborhood_mask, request_mask


@dataclass
class CalibrationBand:
    delta: float          # RC threshold (Property 3)
    epsilon: float        # RS threshold (Property 2)
    dc_tolerance: float   # DC tolerance (Property 1)
    delta_samples: List[float]
    epsilon_samples: List[float]


@dataclass
class CorrectnessResult:
    dc_pass:  bool
    rs_pass:  bool
    rc_pass:  bool
    dc_value: float   # mean |post_attr[F]| — lower is better
    rs_value: float   # mean |post-pre| outside N_L(F) — lower is better
    ece:      float   # mean |post-retrain| inside N_L(F) — lower is better


# ── Property 1: Deletion Completeness ────────────────────────────────────────

def deletion_completeness_value(post_attr: torch.Tensor, request: ForgetRequest) -> float:
    seeds = request.seed_nodes().long()
    valid = seeds[seeds < post_attr.numel()]
    if valid.numel() == 0:
        return 0.0
    return float(torch.mean(torch.abs(post_attr[valid])).item())


# ── Property 2: Retention Stability ──────────────────────────────────────────

def retention_stability_value(
    pre_attr: torch.Tensor, post_attr: torch.Tensor, neighborhood_nodes: torch.Tensor
) -> float:
    outside = outside_neighborhood_mask(pre_attr.numel(), neighborhood_nodes)
    if outside.sum() == 0:
        return 0.0
    return float(torch.mean(torch.abs(post_attr[outside] - pre_attr[outside])).item())


# ── Property 3: Retrain Calibration / ECE ────────────────────────────────────

def explanation_calibration_error(
    post_attr: torch.Tensor, retrain_attr: torch.Tensor, neighborhood_nodes: torch.Tensor
) -> float:
    """Core new metric: mean |post − retrain| within architecturally-correct N_L(F)."""
    if neighborhood_nodes.numel() == 0:
        return 0.0
    idx = neighborhood_nodes.long()
    valid = idx[idx < min(post_attr.numel(), retrain_attr.numel())]
    if valid.numel() == 0:
        return 0.0
    return float(torch.mean(torch.abs(post_attr[valid] - retrain_attr[valid])).item())


# ── Calibration band estimation ───────────────────────────────────────────────

def estimate_calibration_band(
    reference_attr: torch.Tensor,
    retrain_attrs: Sequence[torch.Tensor],
    neighborhood_nodes: torch.Tensor,
    calibration_quantile: float,
    dc_tolerance: float,
) -> CalibrationBand:
    """Estimate δ and ε thresholds from multiple independent retrains.

    δ (RC threshold) = q-th quantile of ECE between independent retrains.
    ε (RS threshold) = q-th quantile of outside-neighbourhood drift between retrains.
    """
    outside = outside_neighborhood_mask(reference_attr.numel(), neighborhood_nodes)
    idx = neighborhood_nodes.long()
    valid_idx = idx[idx < reference_attr.numel()]

    delta_samples:   List[float] = []
    epsilon_samples: List[float] = []

    for attr in retrain_attrs:
        n = min(reference_attr.numel(), attr.numel())
        if valid_idx.numel() > 0:
            vi = valid_idx[valid_idx < n]
            delta_samples.append(
                float(torch.mean(torch.abs(attr[vi] - reference_attr[vi])).item())
                if vi.numel() > 0 else 0.0
            )
        else:
            delta_samples.append(0.0)
        out_valid = outside[:n] if n < outside.numel() else outside
        if out_valid.sum() > 0:
            epsilon_samples.append(
                float(torch.mean(torch.abs(attr[:n][out_valid] - reference_attr[:n][out_valid])).item())
            )
        else:
            epsilon_samples.append(0.0)

    if not delta_samples:
        delta_samples = [0.0]
    if not epsilon_samples:
        epsilon_samples = [0.0]

    delta   = float(np.quantile(np.array(delta_samples,   dtype=float), calibration_quantile))
    epsilon = float(np.quantile(np.array(epsilon_samples, dtype=float), calibration_quantile))
    return CalibrationBand(
        delta=delta, epsilon=epsilon, dc_tolerance=dc_tolerance,
        delta_samples=delta_samples, epsilon_samples=epsilon_samples,
    )


# ── Full correctness check ────────────────────────────────────────────────────

def correctness_from_properties(
    pre_attr: torch.Tensor,
    post_attr: torch.Tensor,
    retrain_attr: torch.Tensor,
    request: ForgetRequest,
    neighborhood_nodes: torch.Tensor,
    band: CalibrationBand,
) -> CorrectnessResult:
    dc  = deletion_completeness_value(post_attr, request)
    rs  = retention_stability_value(pre_attr, post_attr, neighborhood_nodes)
    ece = explanation_calibration_error(post_attr, retrain_attr, neighborhood_nodes)
    return CorrectnessResult(
        dc_pass  = bool(dc  <= band.dc_tolerance),
        rs_pass  = bool(rs  <= band.epsilon),
        rc_pass  = bool(ece <= band.delta),
        dc_value = dc,
        rs_value = rs,
        ece      = ece,
    )


def residual_attribution_percent(attr: torch.Tensor, request: ForgetRequest) -> float:
    total = float(attr.abs().sum().item())
    if total == 0.0:
        return 0.0
    seeds = request.seed_nodes().long()
    valid = seeds[seeds < attr.numel()]
    if valid.numel() == 0:
        return 0.0
    return float(attr[valid].abs().sum().item() / total * 100.0)


def heatmap_shift(pre: torch.Tensor, post: torch.Tensor) -> float:
    n = min(pre.numel(), post.numel())
    return float(torch.mean(torch.abs(pre[:n] - post[:n])).item())


def explainability_score_deviation(
    pre: torch.Tensor, post: torch.Tensor, mask: torch.Tensor
) -> float:
    valid = mask[:min(pre.numel(), post.numel(), mask.numel())]
    if valid.sum() == 0:
        return 0.0
    n = valid.numel()
    return float(torch.mean(torch.abs(pre[:n][valid] - post[:n][valid])).item())


def graph_edit_distance(
    pre_edges: Set[Tuple[int, int]], post_edges: Set[Tuple[int, int]]
) -> int:
    return int(len(pre_edges.symmetric_difference(post_edges)))


def auxiliary_metrics(
    pre_attr: torch.Tensor,
    post_attr: torch.Tensor,
    retrain_attr: torch.Tensor,
    request: ForgetRequest,
    neighborhood_nodes: torch.Tensor,
    pre_edges: Set[Tuple[int, int]],
    post_edges: Set[Tuple[int, int]],
) -> Dict[str, float]:
    n = min(pre_attr.numel(), post_attr.numel())
    req_mask   = request_mask(n, request)
    scope_mask = torch.zeros(n, dtype=torch.bool)
    nn_valid   = neighborhood_nodes[neighborhood_nodes < n]
    if nn_valid.numel() > 0:
        scope_mask[nn_valid.long()] = True
    combined_mask = req_mask | scope_mask

    return {
        "ra_pre":       residual_attribution_percent(pre_attr,    request),
        "ra_post":      residual_attribution_percent(post_attr,   request),
        "ra_retrain":   residual_attribution_percent(retrain_attr, request),
        "ra_delta":     (residual_attribution_percent(pre_attr, request)
                         - residual_attribution_percent(post_attr, request)),
        "hs":           heatmap_shift(pre_attr, post_attr),
        "esd_request":  explainability_score_deviation(pre_attr, post_attr, req_mask),
        "esd_scope":    explainability_score_deviation(pre_attr, post_attr, combined_mask),
        "ged":          float(graph_edit_distance(pre_edges, post_edges)),
        "ece":          explanation_calibration_error(post_attr, retrain_attr, neighborhood_nodes),
    }
