from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional
import math
import shlex
import subprocess
import time

import torch

from .config import ExperimentConfig
from .data import ForgetRequest, apply_forget_request
from .official_io import load_official_artifact, request_from_artifact, save_request_payload


@dataclass
class OfficialBackendResult:
    method: str
    impl_label: str
    data: object
    runtime_sec: float
    notes: str
    pre_attr: Optional[torch.Tensor] = None
    post_attr: Optional[torch.Tensor] = None
    baseline_util: Optional[Dict[str, float]] = None
    post_util: Optional[Dict[str, float]] = None
    mi_pre: Optional[float] = None
    mi_post: Optional[float] = None
    resolved_request: Optional[ForgetRequest] = None


class OfficialBackendRunner:
    def __init__(self, cfg: ExperimentConfig, xgu_root: Path):
        self.cfg = cfg
        self.xgu_root = xgu_root
        self.repos_root = Path(cfg.official.repos_dir).resolve()
        self.artifacts_root = Path(cfg.official.artifacts_dir).resolve()
        self.artifacts_root.mkdir(parents=True, exist_ok=True)
        self.request_dir = self.artifacts_root / "requests"
        self.request_dir.mkdir(parents=True, exist_ok=True)

    def _repo_dir(self, method: str) -> Path:
        name_map = {
            "gnndelete": self.cfg.official.gnndelete_repo_dirname,
            "grapheraser": self.cfg.official.grapheraser_repo_dirname,
            "idea": self.cfg.official.idea_repo_dirname,
            "agu": self.cfg.official.agu_repo_dirname,
        }
        return (self.repos_root / name_map[method]).resolve()

    def _env_name(self, method: str) -> str:
        env_map = {
            "gnndelete": self.cfg.official.env_gnndelete,
            "grapheraser": self.cfg.official.env_grapheraser,
            "idea": self.cfg.official.env_idea,
            "agu": self.cfg.official.env_agu,
        }
        return env_map[method]

    def _bridge_script(self, method: str) -> Path:
        return (self.xgu_root / "bridges" / f"xgu_{method}_runner.py").resolve()

    def _artifact_path(self, method: str) -> Path:
        stem = f"{method}_{self.cfg.dataset}_{self.cfg.backbone}_{self.cfg.granularity}_{self.cfg.explainer}_seed{self.cfg.seed}.pt"
        return self.artifacts_root / stem

    def _request_path(self, method: str) -> Path:
        stem = f"{method}_{self.cfg.dataset}_{self.cfg.backbone}_{self.cfg.granularity}_{self.cfg.explainer}_seed{self.cfg.seed}.json"
        return self.request_dir / stem

    def _launch_cmd(self, method: str, repo_root: Path, request_path: Path, artifact_path: Path) -> list[str]:
        bridge = self._bridge_script(method)
        if self.cfg.official.launcher == "conda":
            return [
                "conda", "run", "-n", self._env_name(method),
                "python", str(bridge),
                "--repo-root", str(repo_root),
                "--request-file", str(request_path),
                "--artifact-file", str(artifact_path),
            ]
        if self.cfg.official.launcher == "system":
            return [
                "python", str(bridge),
                "--repo-root", str(repo_root),
                "--request-file", str(request_path),
                "--artifact-file", str(artifact_path),
            ]
        raise ValueError(f"Unsupported launcher mode: {self.cfg.official.launcher}")

    def _invoke(self, method: str, original_data, request: ForgetRequest) -> OfficialBackendResult:
        repo_root = self._repo_dir(method)
        bridge = self._bridge_script(method)
        if not bridge.exists():
            raise FileNotFoundError(f"Bridge script not found: {bridge}")
        if not repo_root.exists():
            raise FileNotFoundError(
                f"Official repo directory not found for {method}: {repo_root}. "
                f"Clone the repo and/or adjust --official-repos-dir."
            )

        request_path = self._request_path(method)
        artifact_path = self._artifact_path(method)
        save_request_payload(request_path, self.cfg, request)

        cmd = self._launch_cmd(method, repo_root, request_path, artifact_path)
        started = time.perf_counter()
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        runtime = time.perf_counter() - started
        if proc.returncode != 0:
            raise RuntimeError(
                f"Official backend failed for {method}.\n"
                f"Command: {' '.join(shlex.quote(c) for c in cmd)}\n"
                f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}"
            )
        if not artifact_path.exists():
            raise FileNotFoundError(
                f"Expected official artifact not produced: {artifact_path}.\n"
                f"Bridge stdout:\n{proc.stdout}\n\nBridge stderr:\n{proc.stderr}"
            )

        artifact = load_official_artifact(artifact_path)
        resolved_request = request_from_artifact(artifact) or request
        pruned, _ = apply_forget_request(original_data, resolved_request)

        def _maybe_tensor(name: str) -> Optional[torch.Tensor]:
            value = artifact.get(name)
            if value is None:
                return None
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().float()
            return torch.tensor(value, dtype=torch.float)

        def _maybe_util(name: str) -> Optional[Dict[str, float]]:
            value = artifact.get(name)
            if value is None:
                return None
            return {
                "accuracy": float(value.get("accuracy", float("nan"))),
                "macro_f1": float(value.get("macro_f1", float("nan"))),
            }

        return OfficialBackendResult(
            method=method,
            impl_label=f"official/{method}",
            data=pruned,
            runtime_sec=float(artifact.get("runtime_sec", runtime)),
            notes=str(artifact.get("notes", "")),
            pre_attr=_maybe_tensor("pre_attr"),
            post_attr=_maybe_tensor("post_attr"),
            baseline_util=_maybe_util("baseline_util"),
            post_util=_maybe_util("post_util"),
            mi_pre=float(artifact.get("mi_pre", float("nan"))),
            mi_post=float(artifact.get("mi_post", float("nan"))),
            resolved_request=resolved_request,
        )

    def run(self, method: str, original_data, request: ForgetRequest) -> OfficialBackendResult:
        return self._invoke(method=method, original_data=original_data, request=request)
