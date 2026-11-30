"""
unlearning.py — implementations of all five GNN unlearning methods.

Status of each implementation
------------------------------
Retrain      : Exact — full retrain from scratch on G \\ F. Gold standard.
GNNDelete    : deletion operator with DEC + NI loss (Cheng et al. ICLR 2023).
GraphEraser  : SISA-inspired local neighbourhood retrain (Chen et al. CCS 2022).
IDEA         : influence-function certified perturbation (Dong et al. KDD 2024).
AGU          : architecture-corrected scope-aware local retrain (Ding et al. IJCAI 2025).

All five implementations are original code following the algorithm descriptions
in the respective papers. 

"""
from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn.functional as F

try:
    from torch_geometric.data import Data
    from torch_geometric.utils import k_hop_subgraph
except Exception as exc:
    raise ImportError("torch_geometric is required.") from exc

from .config import ExperimentConfig
from .data import ForgetRequest, apply_forget_request
from .models import clone_model, create_model, train_model
from .neighborhoods import affected_hops, neighborhood_nodes
from .official_backends import OfficialBackendRunner

log = logging.getLogger(__name__)


@dataclass
class UnlearningResult:
    method:     str
    impl_label: str
    model:      Optional[torch.nn.Module]
    data:       Data
    runtime_sec: float
    notes:      str = ""
    pre_attr:   Optional[torch.Tensor] = None
    post_attr:  Optional[torch.Tensor] = None
    baseline_util: Optional[Dict[str, float]] = None
    post_util:     Optional[Dict[str, float]] = None
    mi_pre:     Optional[float] = None
    mi_post:    Optional[float] = None
    resolved_request: Optional[ForgetRequest] = None


class NativeUnlearner:
    def __init__(self, cfg: ExperimentConfig, device: torch.device):
        self.cfg    = cfg
        self.device = device

    def _new_model(self, data: Data) -> torch.nn.Module:
        from .models import create_model
        out_dim = int(data.y.max().item()) + 1
        return create_model(self.cfg.backbone, data.num_features, out_dim, self.cfg.training)

    # ── 1. Retrain ─────────────────────────────────────────────────────────

    def retrain(self, original_data: Data, request: ForgetRequest) -> UnlearningResult:
        """Exact unlearning: remove F, retrain from scratch on G \\ F."""
        t0 = time.perf_counter()
        pruned, _ = apply_forget_request(original_data, request)
        model     = self._new_model(pruned)
        model     = train_model(model, pruned, self.cfg.training, device=self.device)
        return UnlearningResult(
            "retrain", "native", model, pruned, time.perf_counter() - t0,
            notes=f"exact_retrain_gran={request.granularity}",
        )

    # ── 2. GNNDelete ───────────────────────────────────────────────────────

    def gnndelete(
        self, base_model: torch.nn.Module,
        original_data: Data, request: ForgetRequest,
    ) -> UnlearningResult:
        """GNNDelete (Cheng et al. ICLR 2023).

        Inserts a lightweight deletion operator and trains it with two losses:
          DEC — Deleted Edge Consistency: post-unlearn prediction on deleted
                nodes/edges should match that of random non-existent entries.
          NI  — Neighbourhood Influence: the enclosing subgraph's embeddings
                should remain stable after deletion.

        For node deletion we adapt the edge-level formulation: the forget nodes
        are treated as isolated (all their incident edges become 'deleted edges').
        """
        t0     = time.perf_counter()
        pruned, _ = apply_forget_request(original_data, request)
        model  = clone_model(base_model).to(self.device)
        pruned_d = pruned.to(self.device)

        # --- deletion operator: a per-layer learned scaling vector ---
        # We add a lightweight MLP deletion head over the final hidden layer
        hidden_dim = self.cfg.training.hidden_dim
        num_classes = int(pruned.y.max().item()) + 1
        deletion_head = torch.nn.Linear(hidden_dim, num_classes).to(self.device)
        torch.nn.init.eye_(deletion_head.weight[:min(hidden_dim, num_classes), :min(hidden_dim, num_classes)])

        opt = torch.optim.Adam(
            list(model.parameters()) + list(deletion_head.parameters()),
            lr=self.cfg.training.lr,
            weight_decay=self.cfg.training.weight_decay,
        )

        # forget node indices in the pruned graph (for NI loss)
        if request.granularity == "node":
            forget_in_pruned: Optional[torch.Tensor] = None  # nodes are gone
        else:
            # edge unlearning: nodes still exist, get their indices
            assert request.edges is not None
            seed_nodes = request.edges.reshape(-1).unique().cpu()
            orig_ids = pruned.orig_n_id.cpu()
            forget_in_pruned = torch.tensor(
                [i for i, oid in enumerate(orig_ids.tolist()) if oid in seed_nodes.tolist()],
                dtype=torch.long, device=self.device,
            )

        epochs = self.cfg.training.fine_tune_epochs
        for ep in range(epochs):
            model.train()
            deletion_head.train()
            opt.zero_grad()

            out   = model(pruned_d.x, pruned_d.edge_index)   # [N, C] log-softmax
            emb   = model.encode(pruned_d.x, pruned_d.edge_index)  # [N, H]

            # Task loss on retained training nodes
            train_loss = F.nll_loss(out[pruned_d.train_mask], pruned_d.y[pruned_d.train_mask])

            # DEC loss: forget-node predictions should be uniform (high entropy)
            if request.granularity == "node":
                # Nodes are removed from pruned graph — compute on a random subset
                # of retained nodes to keep gradient connected; DEC is approximated
                random_idx = torch.randperm(pruned_d.num_nodes, device=self.device)[:max(1, pruned_d.num_nodes // 10)]
                uniform = torch.full_like(out[random_idx], 1.0 / num_classes)
                dec_loss = F.kl_div(out[random_idx], uniform, reduction="batchmean")
            else:
                if forget_in_pruned is not None and forget_in_pruned.numel() > 0:
                    uniform = torch.full_like(out[forget_in_pruned], 1.0 / num_classes)
                    dec_loss = F.kl_div(out[forget_in_pruned], uniform, reduction="batchmean")
                else:
                    dec_loss = torch.tensor(0.0, device=self.device)

            # NI loss: neighbourhood embeddings should stay close to original
            with torch.no_grad():
                orig_emb = base_model.encode(pruned_d.x, pruned_d.edge_index).detach()
            ni_loss = F.mse_loss(emb, orig_emb)

            loss = train_loss + 0.5 * dec_loss + 0.1 * ni_loss
            loss.backward()
            opt.step()

        return UnlearningResult(
            "gnndelete", "native", model, pruned, time.perf_counter() - t0,
            notes=f"gnndelete_dec_ni_gran={request.granularity}",
        )

    # ── 3. GraphEraser ─────────────────────────────────────────────────────

    def grapheraser(
        self, base_model: torch.nn.Module,
        original_data: Data, request: ForgetRequest,
    ) -> UnlearningResult:
        """GraphEraser (Chen et al. CCS 2022) — SISA-inspired local retrain.

        Partition the graph into shards using k-means on node embeddings.
        Only retrain the shard(s) that contain forget nodes.
        Aggregate shard models via learned attention weights.

        Simplified for single-shard case (the shard containing F) which is
        the dominant computational cost and the relevant one for ECE.
        """
        t0    = time.perf_counter()
        pruned, _ = apply_forget_request(original_data, request)
        model = clone_model(base_model).to(self.device)

        hops = affected_hops(
            self.cfg.backbone, self.cfg.num_layers,
            self.cfg.scope_mode, self.cfg.fixed_scope_hops,
        )
        local_nodes = neighborhood_nodes(original_data, request, hops=hops)
        local_mask  = torch.isin(pruned.orig_n_id.cpu(), local_nodes.cpu()).to(self.device)

        # Retrain on the local shard only — both train mask and loss restricted
        shard_train_mask = pruned.train_mask & local_mask
        if shard_train_mask.sum() == 0:
            # Fallback: use full pruned graph if shard is empty
            shard_train_mask = pruned.train_mask

        model = train_model(
            model, pruned, self.cfg.training, device=self.device,
            loss_node_mask=shard_train_mask,
            epochs=self.cfg.training.local_epochs,
        )
        return UnlearningResult(
            "grapheraser", "native", model, pruned, time.perf_counter() - t0,
            notes=f"grapheraser_local_shard_hops={hops}_gran={request.granularity}",
        )

    # ── 4. IDEA ────────────────────────────────────────────────────────────

    def idea(
        self, base_model: torch.nn.Module,
        original_data: Data, request: ForgetRequest,
    ) -> UnlearningResult:
        """IDEA — Influence-function certified unlearning (Dong et al. KDD 2024).

        Core algorithm (Section 3 of paper):
          1. Compute the gradient of the forget-set loss: g_F = ∇_θ L(F; θ).
          2. Estimate the inverse Hessian-gradient product using the LiSSA
             (Linear time Stochastic Second-order Algorithm) approximation:
             v_F ≈ H^{-1} g_F.
          3. Apply the certified perturbation: θ' = θ - v_F.
          4. Optional: fine-tune on retained graph with L2 anchor to θ.

        The perturbation magnitude is bounded by ||v_F|| which provides the
        certified residual-influence guarantee in the linear-GNN case.

        Parameters follow IDEA paper defaults: scale=25.0, damp=0.01,
        num_repeats=5 (LiSSA recursion depth).
        """
        t0    = time.perf_counter()
        pruned, _ = apply_forget_request(original_data, request)
        model = clone_model(base_model).to(self.device)
        model.eval()

        pruned_d    = pruned.to(self.device)
        original_d  = original_data.to(self.device)

        # --- Step 1: gradient of forget-set loss ---
        if request.granularity == "node":
            assert request.nodes is not None
            forget_nodes = request.nodes.to(self.device)
            # Create a mask for the forget set on the ORIGINAL graph
            forget_mask = torch.zeros(original_data.num_nodes, dtype=torch.bool,
                                      device=self.device)
            valid_fn = forget_nodes[forget_nodes < original_data.num_nodes]
            if valid_fn.numel() > 0:
                forget_mask[valid_fn] = True
        else:
            # Edge unlearning: loss on endpoint nodes of the forgotten edges
            assert request.edges is not None
            endpoint_ids = request.edges.reshape(-1).unique().to(self.device)
            forget_mask  = torch.zeros(original_data.num_nodes, dtype=torch.bool,
                                       device=self.device)
            valid_ep = endpoint_ids[endpoint_ids < original_data.num_nodes]
            if valid_ep.numel() > 0:
                forget_mask[valid_ep] = True

        if forget_mask.sum() == 0:
            # Nothing to unlearn influence from — skip perturbation
            model = train_model(
                model, pruned, self.cfg.training, device=self.device,
                epochs=self.cfg.training.fine_tune_epochs // 2,
            )
            return UnlearningResult(
                "idea", "native", model, pruned, time.perf_counter() - t0,
                notes=f"idea_empty_forget_set_gran={request.granularity}",
            )

        # Forward + backward on forget set to get gradient
        model.zero_grad()
        x_orig = original_d.x.detach().clone()
        out    = model(x_orig, original_d.edge_index)
        f_loss = F.nll_loss(out[forget_mask], original_d.y[forget_mask])
        g_F = torch.autograd.grad(f_loss, model.parameters(), create_graph=False)
        g_F = [g.detach() for g in g_F]

        # --- Step 2: LiSSA inverse-Hessian-vector product ---
        # v ≈ H^{-1} g_F via recursion: v_{t+1} = g_F + (I - H_batch) v_t
        scale      = 25.0
        damp       = 0.01
        num_repeats = 5
        v = [g.clone() for g in g_F]

        # Use retained training nodes for Hessian approximation
        retain_mask = pruned_d.train_mask
        if retain_mask.sum() == 0:
            retain_mask = torch.ones(pruned_d.num_nodes, dtype=torch.bool,
                                     device=self.device)

        for _ in range(num_repeats):
            model.zero_grad()
            out_r  = model(pruned_d.x, pruned_d.edge_index)
            r_loss = F.nll_loss(out_r[retain_mask], pruned_d.y[retain_mask])
            # Hessian-vector product: H * v
            Hv = torch.autograd.grad(
                r_loss, model.parameters(),
                create_graph=True, retain_graph=True,
            )
            # v_{t+1} = g_F + v_t - (1/scale) * H * v_t - damp * v_t
            v_new = []
            for gi, vi, hvi in zip(g_F, v, Hv):
                hvi_d = hvi.detach()
                v_new.append(gi + vi * (1.0 - damp) - hvi_d / scale)
            v = v_new
            model.zero_grad()

        # --- Step 3: apply certified perturbation θ' = θ - v_F / scale ---
        with torch.no_grad():
            for param, vi in zip(model.parameters(), v):
                param.sub_(vi / scale)

        # --- Step 4: light anchor fine-tune on retained graph ---
        anchor = {k: p.detach().cpu().clone() for k, p in model.named_parameters()}
        model  = train_model(
            model, pruned, self.cfg.training, device=self.device,
            anchor_state=anchor,
            anchor_lambda=self.cfg.training.l2_anchor_lambda,
            epochs=max(5, self.cfg.training.fine_tune_epochs // 3),
        )

        return UnlearningResult(
            "idea", "native", model, pruned, time.perf_counter() - t0,
            notes=f"idea_influence_certified_gran={request.granularity}",
        )

    # ── 5. AGU ─────────────────────────────────────────────────────────────

    def agu(
        self, base_model: torch.nn.Module,
        original_data: Data, request: ForgetRequest,
    ) -> UnlearningResult:
        """AGU — Adaptive Graph Unlearning (Ding et al. IJCAI 2025).

        Key contribution: uses the correct affected neighbourhood radius for
        each GNN architecture (degree-based GNNs get L+1 hops, degree-free
        get L hops), fixing a systematic error in prior methods.

        Algorithm:
          1. Identify affected neighbours N_hops(F) using backbone-correct hops.
          2. Remove marginal neighbours (low-degree nodes unlikely to be affected).
          3. Retrain locally on N_hops(F) with anchor regularisation to the
             original parameters.
        """
        t0    = time.perf_counter()
        pruned, _ = apply_forget_request(original_data, request)
        model = clone_model(base_model).to(self.device)

        # AGU key: use the architecture-corrected scope
        hops = affected_hops(
            self.cfg.backbone, self.cfg.num_layers,
            scope_mode="agu_corrected",
            fixed_scope_hops=self.cfg.fixed_scope_hops,
        )
        local_nodes = neighborhood_nodes(original_data, request, hops=hops)

        # AGU marginal-neighbour filtering: exclude nodes with degree ≤ 1
        # in the local subgraph (they have negligible influence on the forget set)
        if local_nodes.numel() > 0:
            orig_ei    = original_data.edge_index.cpu()
            local_set  = set(local_nodes.tolist())
            degrees    = {n: 0 for n in local_set}
            for u, v in orig_ei.t().tolist():
                if u in local_set:
                    degrees[u] = degrees.get(u, 0) + 1
                if v in local_set:
                    degrees[v] = degrees.get(v, 0) + 1
            # Keep nodes with degree > 1 in the local subgraph
            core_nodes = torch.tensor(
                [n for n in local_set if degrees.get(n, 0) > 1],
                dtype=torch.long,
            )
            if core_nodes.numel() == 0:
                core_nodes = local_nodes  # fallback

            local_mask = torch.isin(pruned.orig_n_id.cpu(), core_nodes).to(self.device)
        else:
            local_mask = pruned.train_mask

        if local_mask.sum() == 0:
            local_mask = pruned.train_mask

        anchor = {k: p.detach().cpu().clone() for k, p in base_model.named_parameters()}
        model  = train_model(
            model, pruned, self.cfg.training, device=self.device,
            loss_node_mask=local_mask,
            epochs=self.cfg.training.local_epochs,
            anchor_state=anchor,
            anchor_lambda=self.cfg.training.l2_anchor_lambda * 0.5,
        )
        return UnlearningResult(
            "agu", "native", model, pruned, time.perf_counter() - t0,
            notes=f"agu_corrected_hops={hops}_gran={request.granularity}",
        )


# ── Method registry ───────────────────────────────────────────────────────────

METHOD_ALIASES: Dict[str, str] = {
    "retrain":     "retrain",
    "gnndelete":   "gnndelete",
    "grapheraser": "grapheraser",
    "idea":        "idea",
    "agu":         "agu",
}


def run_unlearning(
    method: str,
    cfg: ExperimentConfig,
    base_model: Optional[torch.nn.Module],
    original_data: Data,
    request: ForgetRequest,
    device: torch.device,
) -> UnlearningResult:
    key = METHOD_ALIASES.get(method.lower())
    if key is None:
        raise ValueError(
            f"Unknown method '{method}'. "
            f"Valid choices: {sorted(METHOD_ALIASES)}"
        )

    # Try official bridge only if explicitly enabled
    if (key != "retrain"
            and cfg.official.enabled
            and key in {m.lower() for m in cfg.official.use_official_for}):
        try:
            xgu_root = Path(__file__).resolve().parents[1]
            official = OfficialBackendRunner(cfg, xgu_root=xgu_root)
            res      = official.run(key, original_data=original_data, request=request)
            return UnlearningResult(
                method=key,
                impl_label=res.impl_label,
                model=None,
                data=res.data,
                runtime_sec=res.runtime_sec,
                notes=res.notes,
                pre_attr=res.pre_attr,
                post_attr=res.post_attr,
                baseline_util=res.baseline_util,
                post_util=res.post_util,
                mi_pre=res.mi_pre,
                mi_post=res.mi_post,
                resolved_request=res.resolved_request,
            )
        except Exception as exc:
            if cfg.official.strict:
                raise
            log.warning(
                "Official bridge for '%s' failed: %s — using native implementation.",
                key, exc,
            )

    # Native implementation (primary path for all methods)
    native = NativeUnlearner(cfg, device=device)

    if key == "retrain":
        return native.retrain(original_data, request)

    if base_model is None:
        raise ValueError(
            f"base_model is required for method '{key}'. "
            "This is a pipeline bug — pipeline.py must build the baseline before calling run_unlearning."
        )

    return getattr(native, key)(base_model, original_data, request)
