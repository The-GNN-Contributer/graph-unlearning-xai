#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import time
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common_bridge import (
    attribute,
    classification_metrics,
    clone_state_dict,
    load_request_payload,
    membership_auc,
    request_edges,
    request_nodes,
    resolved_request_payload,
    save_official_artifact,
)


DATASET_MAP = {
    "cora": "cora",
    "citeseer": "citeseer",
    "pubmed": "pubmed",
    "cs": "CS",
    "physics": "Physics",
}


def _repo_root_from_arg(path_str: str) -> Path:
    root = Path(path_str).resolve()
    if (root / "exp_agu.py").exists():
        return root
    if (root / "AGU" / "exp_agu.py").exists():
        return root / "AGU"
    raise FileNotFoundError(f"Could not locate official AGU source under: {root}")


def _normalize_args(repo_root: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    sys.path.insert(0, str(repo_root))
    from parameter_parser import parameter_parser  # type: ignore

    args = parameter_parser()
    if not isinstance(args, dict):
        args = vars(args)
    args["dataset_name"] = DATASET_MAP[payload["dataset"].lower()]
    args["target_model"] = payload["backbone"].upper()
    args["unlearn_task"] = payload["granularity"]
    args["unlearn_ratio"] = float(payload["forget_ratio"])
    args["num_runs"] = 1
    args["cuda"] = -1
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the official AGU backend and export XGU artifacts.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--artifact-file", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = load_request_payload(args.request_file)
    repo_root = _repo_root_from_arg(args.repo_root)
    sys.path.insert(0, str(repo_root))

    from exp_agu import ExpAGU  # type: ignore
    from lib_gnn_model.node_classifier import NodeClassifier  # type: ignore
    from lib_utils.utils import calc_f1, criterionKD  # type: ignore

    nodes = request_nodes(payload)
    edges = request_edges(payload)

    class PatchedAGU(ExpAGU):  # type: ignore
        def __init__(self, xgu_args):
            self._xgu_nodes = nodes
            self._xgu_edges = edges
            self.xgu_pre_state = None
            self.xgu_post_state = None
            super().__init__(xgu_args)

        def unlearning_request(self):  # type: ignore[override]
            self.dataset_train = self.data.train_mask.nonzero(as_tuple=False).view(-1).cpu().numpy() if hasattr(self.data, 'train_mask') else np.arange(self.data.num_nodes)
            self.data.x_unlearn = self.data.x.clone()
            self.data.retrain_mask = self.data.train_mask.clone() if hasattr(self.data, 'train_mask') else torch.ones(self.data.num_nodes, dtype=torch.bool)
            self.data.edge_index_unlearn = self.data.edge_index.clone()
            edge_index = self.data.edge_index.numpy()
            unique_indices = np.where(
                (edge_index[0] < edge_index[1]) &
                (~np.isin(edge_index[0], getattr(self, 'test_indices', np.array([], dtype=np.int64)))) &
                (~np.isin(edge_index[1], getattr(self, 'test_indices', np.array([], dtype=np.int64))))
            )[0]
            if self.args["unlearn_task"] == 'node':
                unique_nodes = self._xgu_nodes.astype(np.int64)
                self.data.node_removed = unique_nodes
                self.data.edge_index_unlearn = self.update_edge_index_unlearn(unique_nodes)
                self.data.retrain_mask[unique_nodes] = False
            elif self.args["unlearn_task"] == 'edge':
                requested = {tuple(sorted((int(u), int(v)))) for u, v in self._xgu_edges.tolist()}
                remove_indices = []
                for idx in unique_indices:
                    u = int(edge_index[0, idx])
                    v = int(edge_index[1, idx])
                    if tuple(sorted((u, v))) in requested:
                        remove_indices.append(int(idx))
                remove_indices = np.asarray(remove_indices, dtype=np.int64)
                remove_edges = edge_index[:, remove_indices] if remove_indices.size > 0 else np.empty((2, 0), dtype=np.int64)
                unique_nodes = np.unique(remove_edges) if remove_edges.size > 0 else np.asarray([], dtype=np.int64)
                remove_mask = torch.zeros(self.data.edge_index.shape[1], dtype=torch.bool)
                if remove_indices.size > 0:
                    remove_mask[remove_indices] = True
                self.data.edge_index_removed = remove_edges
                self.data.edge_index_unlearn = self.update_edge_index_unlearn(unique_nodes, remove_indices)
            else:
                raise ValueError(f"Unsupported AGU bridge task: {self.args['unlearn_task']}")
            if self.args["unlearn_task"] in ['node', 'edge']:
                self.find_potentials()
            self.find_k_hops(unique_nodes)
            self.data.core_node = unique_nodes
            if hasattr(self, 'train_indices'):
                self.data.retain_node = np.setdiff1d(self.train_indices, unique_nodes)

        def _train_model(self):  # type: ignore[override]
            out = super()._train_model()
            self.xgu_pre_state = clone_state_dict(self.target_model.model)
            return out

        def agu_training(self):  # type: ignore[override]
            island_nodes = []
            if self.args["unlearn_task"] == 'feature':
                affected_nodes = self.data.true_affected_nodes
            else:
                if self.target_model_name in ['GCN', 'SGC']:
                    affected_nodes = np.append(self.data.true_affected_nodes, self.data.margin_nodes)
                else:
                    affected_nodes = self.data.true_affected_nodes

            with torch.no_grad():
                self.target_model.model.eval()
                _, ori_x = self.target_model.model(self.data.x, self.data.edge_index)
                _, unlearn_x = self.target_model.model(self.data.x_unlearn, self.data.edge_index_unlearn)
                if self.args["unlearn_task"] == 'edge':
                    affected_nodes = np.append(affected_nodes, self.data.core_node)
                    cos = nn.CosineSimilarity()
                    total_cos = cos(ori_x[affected_nodes], unlearn_x[affected_nodes])
                    k = int(len(affected_nodes) * self.args['affected_ratio'])
                    if k > 0:
                        affected_nodes = affected_nodes[torch.topk(total_cos, k, largest=False).indices.cpu().numpy()]
                if self.args["unlearn_task"] == 'node':
                    island_nodes = self.data.core_node
                elif self.args["unlearn_task"] == 'edge':
                    island_nodes = np.setdiff1d(self.data.core_node, self.data.edge_index_unlearn.unique().cpu().numpy())
                elif self.args["unlearn_task"] == 'feature':
                    island_nodes = self.data.core_node

                empty_edges = torch.from_numpy(np.array([[], []], dtype=np.int64)).to(self.device)
                self.agu_n_margin = len(self.data.margin_nodes)
                self.agu_n_affected = len(affected_nodes)
                self.agu_n_island = len(island_nodes)

                self.target_model.model.eval()
                _, preds_logits = self.target_model.model(self.data.x, self.data.edge_index)
                _, empty_preds_logits = self.target_model.model(self.data.x, empty_edges)
                preds = torch.argmax(preds_logits, axis=1).type_as(self.data.y)

            edge_loss_fcn = nn.MSELoss(reduction='mean')
            temp_model = NodeClassifier(self.num_feats, self.data.num_classes, self.args)
            temp_model.model.load_state_dict(self.target_model.model.state_dict())
            optimizer = torch.optim.SGD(temp_model.model.parameters(), lr=self.args['agu_unlearn_lr'])
            start_time = time.time()
            for _ in range(self.args['agu_epochs']):
                temp_model.model.train()
                optimizer.zero_grad()
                loss_edge, loss_island = 0, 0
                _, unlearn_out = temp_model.model(self.data.x_unlearn, self.data.edge_index_unlearn)
                if self.args['unlearn_task'] in ['node', 'edge'] and hasattr(self.data, 'edge_index_contrast') and self.data.edge_index_contrast.numel() > 0:
                    deleted_feats = torch.cat([unlearn_out[self.data.edge_index_contrast[0]], unlearn_out[self.data.edge_index_contrast[1]]], dim=1)
                    potential_feats = torch.cat([preds_logits[self.data.edge_index_potential[0]], preds_logits[self.data.edge_index_potential[1]]], dim=1)
                    loss_edge = edge_loss_fcn(potential_feats, deleted_feats)
                if self.args['unlearn_task'] in ['node', 'feature'] and len(island_nodes) > 0:
                    loss_island = criterionKD(unlearn_out[island_nodes], empty_preds_logits[island_nodes])
                if len(affected_nodes) > 0:
                    loss_affcted = F.cross_entropy(unlearn_out[affected_nodes], preds[affected_nodes])
                else:
                    loss_affcted = 0.0 * unlearn_out.sum()
                loss = -loss_island + loss_affcted + self.args['edge_weight'] * loss_edge
                loss.backward()
                optimizer.step()
            unlearn_time = time.time() - start_time
            self.xgu_post_state = clone_state_dict(temp_model.model)
            temp_model.model.eval()
            _, test_out = temp_model.model(self.data.x_unlearn, self.data.edge_index_unlearn)
            out = F.softmax(test_out, dim=-1)
            y_hat = out.cpu().detach().numpy()
            y = self.data.y.cpu()
            test_f1 = calc_f1(y, y_hat, self.data.test_mask)
            return unlearn_time, test_f1

    official_args = _normalize_args(repo_root, payload)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    started = time.perf_counter()
    runner = PatchedAGU(official_args)
    runtime = time.perf_counter() - started

    pre_model = copy.deepcopy(runner.target_model.model)
    pre_model.load_state_dict(runner.xgu_pre_state, strict=False)
    post_model = copy.deepcopy(runner.target_model.model)
    post_model.load_state_dict(runner.xgu_post_state, strict=False)

    pre_x = runner.data.x
    pre_edge_index = runner.data.edge_index
    post_x = getattr(runner.data, 'x_unlearn', runner.data.x)
    post_edge_index = getattr(runner.data, 'edge_index_unlearn', runner.data.edge_index)
    y = runner.data.y
    test_mask = runner.data.test_mask

    pre_attr = attribute(pre_model, pre_x, pre_edge_index, payload['explainer'], device=device)
    post_attr = attribute(post_model, post_x, post_edge_index, payload['explainer'], device=device)
    baseline_util = classification_metrics(pre_model, pre_x, pre_edge_index, y, test_mask, device=device)
    post_util = classification_metrics(post_model, post_x, post_edge_index, y, test_mask, device=device)

    mi_pre = float('nan')
    mi_post = float('nan')
    if bool(payload.get('mi_eval', True)):
        mi_pre = membership_auc(
            pre_model, pre_x, pre_edge_index, y,
            granularity=payload['granularity'],
            nodes=request_nodes(payload),
            edges=request_edges(payload),
            seed=int(payload['seed']),
            device=device,
        )
        mi_post = membership_auc(
            post_model, post_x, post_edge_index, y,
            granularity=payload['granularity'],
            nodes=request_nodes(payload),
            edges=request_edges(payload),
            seed=int(payload['seed']),
            device=device,
        )

    resolved_req = resolved_request_payload(
        payload,
        nodes=request_nodes(payload).tolist() if payload['granularity'] == 'node' else None,
        edges=request_edges(payload).tolist() if payload['granularity'] == 'edge' else None,
    )
    save_official_artifact(
        args.artifact_file,
        {
            'method': 'agu',
            'source_repo': str(repo_root),
            'runtime_sec': float(runtime),
            'pre_attr': pre_attr,
            'post_attr': post_attr,
            'baseline_util': baseline_util,
            'post_util': post_util,
            'mi_pre': mi_pre,
            'mi_post': mi_post,
            'resolved_request': resolved_req,
            'notes': 'official_agu_bridge',
        },
    )


if __name__ == '__main__':
    main()
