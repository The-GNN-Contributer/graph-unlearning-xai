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


class XGUIDEA:  # thin wrapper around official IDEA class loaded dynamically
    def __init__(self, repo_root: Path, args: Dict[str, Any], payload: Dict[str, Any]):
        self.repo_root = repo_root
        self.payload = payload
        sys.path.insert(0, str(repo_root))
        from src.idea import IDEA as OfficialIDEA  # type: ignore

        nodes = request_nodes(payload)
        edges = request_edges(payload)
        granularity = payload["granularity"]

        class PatchedIDEA(OfficialIDEA):  # type: ignore
            def __init__(self, args):
                self._xgu_nodes = nodes
                self._xgu_edges = edges
                self.xgu_pre_state = None
                self.xgu_post_state = None
                super().__init__(args)

            def unlearning_request(self):  # type: ignore[override]
                self.logger.debug(
                    "Train data #.Nodes: %f, #.Edges: %f" % (self.data.num_nodes, self.data.num_edges)
                )
                self.data.x_unlearn = self.data.x.clone()
                self.data.edge_index_unlearn = self.data.edge_index.clone()
                edge_index = self.data.edge_index.numpy()
                unique_indices = np.where(edge_index[0] < edge_index[1])[0]
                if self.args["unlearn_task"] == "node":
                    unique_nodes = self._xgu_nodes.astype(np.int64)
                    self.data.edge_index_unlearn = self.update_edge_index_unlearn(unique_nodes)
                    self.samples_to_be_unlearned = float(len(unique_nodes))
                    self.attack_preparations["removed_nodes"] = unique_nodes
                elif self.args["unlearn_task"] == "edge":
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
                    self.attack_preparations["removed_edges"] = remove_edges
                    self.data.edge_index_unlearn = self.update_edge_index_unlearn(unique_nodes, remove_indices)
                    self.samples_to_be_unlearned = 0.0
                else:
                    raise ValueError(f"Unsupported unlearn_task for XGU bridge: {self.args['unlearn_task']}")
                self.find_k_hops(unique_nodes)

            def approxi(self, res_tuple):  # type: ignore[override]
                self.xgu_pre_state = clone_state_dict(self.target_model.model)
                out = super().approxi(res_tuple)
                self.xgu_post_state = clone_state_dict(self.target_model.model)
                return out

        self.runner = PatchedIDEA(args)


def _repo_root_from_arg(path_str: str) -> Path:
    root = Path(path_str).resolve()
    if (root / "src" / "idea.py").exists():
        return root
    if (root / "IDEA" / "src" / "idea.py").exists():
        return root / "IDEA"
    raise FileNotFoundError(f"Could not locate official IDEA source under: {root}")


def _normalize_args(repo_root: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    sys.path.insert(0, str(repo_root))
    from src.parameter_parser import parameter_parser  # type: ignore

    args = parameter_parser()
    if not isinstance(args, dict):
        args = vars(args)
    args["dataset_name"] = DATASET_MAP[payload["dataset"].lower()]
    args["target_model"] = payload["backbone"].upper()
    args["unlearn_task"] = payload["granularity"]
    args["unlearn_ratio"] = float(payload["forget_ratio"])
    args["is_train_target_model"] = True
    args["is_retrain"] = False
    args["is_use_node_feature"] = True
    args["num_runs"] = 1
    args["seeds"] = int(payload["seed"])
    args["write"] = False
    args["file_name"] = "xgu_bridge"
    args["cuda"] = -1
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the official IDEA backend and export XGU artifacts.")
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--request-file", required=True)
    parser.add_argument("--artifact-file", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = load_request_payload(args.request_file)
    repo_root = _repo_root_from_arg(args.repo_root)
    official_args = _normalize_args(repo_root, payload)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    started = time.perf_counter()
    wrapper = XGUIDEA(repo_root, official_args, payload)
    runtime = time.perf_counter() - started
    runner = wrapper.runner

    pre_model = copy.deepcopy(runner.target_model.model)
    pre_model.load_state_dict(runner.xgu_pre_state, strict=False)
    post_model = copy.deepcopy(runner.target_model.model)
    post_model.load_state_dict(runner.xgu_post_state, strict=False)

    pre_x = runner.data.x
    pre_edge_index = runner.data.edge_index
    post_x = getattr(runner.data, "x_unlearn", runner.data.x)
    post_edge_index = getattr(runner.data, "edge_index_unlearn", runner.data.edge_index)
    y = runner.data.y
    test_mask = runner.data.test_mask

    pre_attr = attribute(pre_model, pre_x, pre_edge_index, payload["explainer"], device=device)
    post_attr = attribute(post_model, post_x, post_edge_index, payload["explainer"], device=device)
    baseline_util = classification_metrics(pre_model, pre_x, pre_edge_index, y, test_mask, device=device)
    post_util = classification_metrics(post_model, post_x, post_edge_index, y, test_mask, device=device)

    mi_pre = float("nan")
    mi_post = float("nan")
    if bool(payload.get("mi_eval", True)):
        mi_pre = membership_auc(
            pre_model, pre_x, pre_edge_index, y,
            granularity=payload["granularity"],
            nodes=request_nodes(payload),
            edges=request_edges(payload),
            seed=int(payload["seed"]),
            device=device,
        )
        mi_post = membership_auc(
            post_model, post_x, post_edge_index, y,
            granularity=payload["granularity"],
            nodes=request_nodes(payload),
            edges=request_edges(payload),
            seed=int(payload["seed"]),
            device=device,
        )

    resolved_req = resolved_request_payload(
        payload,
        nodes=request_nodes(payload).tolist() if payload["granularity"] == "node" else None,
        edges=request_edges(payload).tolist() if payload["granularity"] == "edge" else None,
    )
    save_official_artifact(
        args.artifact_file,
        {
            "method": "idea",
            "source_repo": str(repo_root),
            "runtime_sec": float(runtime),
            "pre_attr": pre_attr,
            "post_attr": post_attr,
            "baseline_util": baseline_util,
            "post_util": post_util,
            "mi_pre": mi_pre,
            "mi_post": mi_post,
            "resolved_request": resolved_req,
            "notes": "official_idea_bridge",
        },
    )


if __name__ == "__main__":
    main()
