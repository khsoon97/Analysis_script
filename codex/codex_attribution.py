#!/usr/bin/env python3
"""CODEX Attribution Utilities: Frozen XGB+MLP permutation importance (PFI) and ALE marker response.

Inputs:
  - OUTPUT_DIR/mv1_step02.h5ad or OUTPUT_DIR/mv1_step04B_pan_cell.h5ad
  - OUTPUT_DIR/{stage_key}__model_manifest.json and {stage_key}__iter_{001..100}__*
  - For ALE: PFI summary artifacts resolved from OUTPUT_DIR first, then INPUT_DIR as fallback.

Outputs:
  - PFI mode: {prefix}__pfi_run.json, {prefix}__selected_read_only_input_audit.csv,
    {prefix}__class_feature_joint_importance_summary.csv,
    {prefix}__paired_iteration_top20_attribution_frequency.csv,
    {prefix}__paired_iteration_vs_ensemble_reconciliation.csv
  - ALE mode: {prefix}__ale_run.json, {prefix}__ale_bin_support.csv,
    {prefix}__paired_iteration_{patient_bin_response,class_feature_response,ale_curve}.csv.gz,
    {prefix}__class_feature_marker_response_summary.csv,
    {prefix}__source_importance_frequency_join_audit.csv,
    {prefix}__baseline_saved_annotation_agreement_audit.csv

Manages the isolated CUDA-only MLP inference worker (`codex_mlp_worker.py --mode cuda-worker`)
and performs no filesystem mutations on import.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import math
import os
import random
import select
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

sys.dont_write_bytecode = True

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import xgboost as xgb
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from codex_common import (
    _align_probability_columns,
    _predict_mlp,
    iteration_artifact_path,
    stage_manifest_path,
)

# ── Configuration and Shared Helpers ─────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
MLP_CUDA_WORKER = SCRIPT_DIR / "codex_mlp_worker.py"

RANDOM_SEED = 42
CV_TEST_SIZE = 0.30
MODEL_KEYS = ("XGB", "MLP")


@dataclass(frozen=True)
class Config:
    importance_iterations: int | None
    permutation_repeats: int
    max_cells_per_class_patient: int
    random_seed: int
    device: str
    batch_size: int
    hash_inputs: bool
    synthetic_smoke: bool


def lock_randomness(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, np.ndarray, pd.Index)):
        return [json_ready(v) for v in list(value)]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return value.name
    if value is pd.NA:
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(json_ready(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _estimate_exchange_scratch_bytes(
    max_rows: int,
    n_features: int,
    n_classes: int,
) -> int:
    """Estimate peak scratch bytes for one MLP worker input/output exchange."""
    rows = max(1, int(max_rows))
    raw_bytes = rows * (int(n_features) + int(n_classes)) * 4
    return int(math.ceil(raw_bytes * 1.15))


def _count_stage_eligible_cells(
    checkpoint_path: Path,
    *,
    route_column: str | None = None,
    route_value: str | None = None,
    exact_dlbcl_match: bool = False,
) -> int:
    """Count eligible DLBCL cells in backed read-only mode without loading X."""
    if not checkpoint_path.is_file():
        return 0
    adata = ad.read_h5ad(checkpoint_path, backed="r")
    try:
        obs = adata.obs
        if "Disease" not in obs.columns:
            return int(adata.n_obs)
        if exact_dlbcl_match:
            mask = obs["Disease"].astype("string").str.strip().eq("DLBCL")
        else:
            mask = obs["Disease"].astype("string").str.contains("DLBCL", na=False)
        if route_column is not None and route_column in obs.columns:
            mask = mask & obs[route_column].astype("string").eq(str(route_value))
        return int(mask.sum())
    finally:
        adata.file.close()


def _estimate_ale_stage_scratch_bytes(
    total_eligible_cells: int,
    n_features: int,
    n_classes: int,
    cell_chunk_size: int,
) -> int:
    """Compute exact per-request scratch bytes for one ALE stage.

    `predict_mlp_with_exact_boundaries` dispatches one feature's lower/upper pair
    (`2 * chunk_rows`) per worker call even in `fast` profile, whereas baseline
    inference dispatches all eligible stage cells (`total_eligible_cells`) once.
    """
    n_cells = max(1, int(total_eligible_cells))
    chunk_rows = min(n_cells, int(cell_chunk_size))
    row_bytes = (int(n_features) + int(n_classes)) * 4
    baseline_bytes = n_cells * row_bytes
    single_feature_perturbation_bytes = chunk_rows * 2 * row_bytes
    return int(max(baseline_bytes, single_feature_perturbation_bytes) * 1.15)


def _estimate_ale_scratch_bytes(
    stages: Sequence[FrozenResponseStage],
    profile: ExecutionProfile,
) -> int:
    """Compute required scratch bytes dynamically from eligible stage cells and profile."""
    peak_bytes = 0
    for stage in stages:
        eligible = _count_stage_eligible_cells(
            stage.checkpoint_path,
            route_column=stage.route_column,
            route_value=stage.route_value,
            exact_dlbcl_match=True,
        )
        peak_bytes = max(
            peak_bytes,
            _estimate_ale_stage_scratch_bytes(
                eligible,
                stage.feature_count,
                len(stage.expected_classes),
                profile.cell_chunk_size,
            ),
        )
    return peak_bytes


def _estimate_pfi_scratch_bytes(config: PfiRunConfig) -> int:
    """Compute required scratch bytes dynamically from eligible PFI cells and chunk limit."""
    peak_bytes = 0
    for stage in config.stages:
        eligible = _count_stage_eligible_cells(
            stage.checkpoint_path,
            route_column=stage.route_column,
            route_value=stage.route_value,
            exact_dlbcl_match=stage.exact_dlbcl_match,
        )
        n_cells = max(1, eligible)
        features_per_chunk = max(1, min(stage.feature_count, config.max_stacked_rows // n_cells))
        max_rows = features_per_chunk * n_cells
        peak_bytes = max(
            peak_bytes,
            _estimate_exchange_scratch_bytes(
                max_rows, stage.feature_count, len(stage.expected_classes)
            ),
        )
    return peak_bytes


def _resolve_scratch_parent(
    exchange_parent: Path | None = None,
    *,
    min_free_bytes: int = 0,
) -> Path | None:
    """Select scratch directory for MLP exchange, checking free space and ALE_SCRATCH_DIR."""
    if exchange_parent is not None:
        candidate = Path(exchange_parent).resolve()
        candidate.mkdir(parents=True, exist_ok=True)
        if min_free_bytes > 0 and shutil.disk_usage(candidate).free < min_free_bytes:
            raise OSError(
                f"Insufficient scratch space in {candidate.name} "
                f"(required={min_free_bytes} bytes)."
            )
        return candidate

    env_scratch = os.environ.get("ALE_SCRATCH_DIR", "").strip()
    if env_scratch:
        candidate = Path(env_scratch).expanduser().resolve()
        candidate.mkdir(parents=True, exist_ok=True)
        if min_free_bytes > 0 and shutil.disk_usage(candidate).free < min_free_bytes:
            raise OSError(
                f"Insufficient scratch space in ALE_SCRATCH_DIR ({candidate.name}; "
                f"required={min_free_bytes} bytes)."
            )
        return candidate

    shm_root = Path("/dev/shm")
    if shm_root.is_dir():
        if min_free_bytes <= 0 or shutil.disk_usage(shm_root).free >= min_free_bytes:
            return shm_root

    fallback = Path(tempfile.gettempdir()).resolve()
    if min_free_bytes > 0 and shutil.disk_usage(fallback).free < min_free_bytes:
        raise OSError(
            "Insufficient free scratch space in /dev/shm and system temp directory; "
            "set ALE_SCRATCH_DIR to a directory with sufficient free space."
        )
    return fallback


def resolve_pfi_dir(output_dir: Path, input_dir: Path, prefix: str) -> Path:
    """Resolve PFI artifacts from OUTPUT_DIR first, falling back to INPUT_DIR."""
    out_root = Path(output_dir)
    if (out_root / f"{prefix}__pfi_run.json").is_file():
        return out_root
    return Path(input_dir)


class CudaMLPWorker:
    """Persistent CUDA-only worker isolated from XGBoost and AnnData imports."""

    def __init__(
        self,
        seed: int,
        exchange_parent: Path | None = None,
        response_timeout: float = 600.0,
        min_free_bytes: int = 0,
    ) -> None:
        if not MLP_CUDA_WORKER.is_file():
            raise FileNotFoundError(MLP_CUDA_WORKER.name)
        self.response_timeout = float(response_timeout)
        base = _resolve_scratch_parent(exchange_parent, min_free_bytes=min_free_bytes)
        self.exchange_root = Path(
            tempfile.mkdtemp(prefix="mlp_cuda_exchange_", dir=base)
        ).resolve()
        self.stderr_path = self.exchange_root / "worker_stderr.log"
        self.stderr_handle = self.stderr_path.open("w+", encoding="utf-8")
        self.process: subprocess.Popen[str] | None = None
        self.counter = 0
        self.info: dict[str, Any] = {}
        try:
            environment = os.environ.copy()
            environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            environment["PYTHONUNBUFFERED"] = "1"
            environment["PYTHONDONTWRITEBYTECODE"] = "1"
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    str(MLP_CUDA_WORKER),
                    "--mode",
                    "cuda-worker",
                    "--exchange-root",
                    str(self.exchange_root),
                    "--seed",
                    str(int(seed)),
                ],
                cwd=SCRIPT_DIR,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.stderr_handle,
                text=True,
                bufsize=1,
                env=environment,
            )
            response = self._read_response(timeout=120.0)
            if response.get("status") != "ready" or response.get("device") != "cuda":
                raise RuntimeError(f"CUDA MLP worker preflight failed: {response}")
            self.info = response
        except Exception:
            self.close()
            raise

    def _stderr_text(self) -> str:
        try:
            self.stderr_handle.flush()
            return self.stderr_path.read_text(encoding="utf-8", errors="replace")[-12000:]
        except Exception:
            return ""

    def _read_response(self, timeout: float | None = None) -> dict[str, Any]:
        if self.process is None or self.process.stdout is None:
            raise RuntimeError("CUDA MLP worker is not running")
        deadline = time.monotonic() + (
            self.response_timeout if timeout is None else float(timeout)
        )
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out waiting for CUDA MLP worker. stderr={self._stderr_text()}"
                )
            readable, _, _ = select.select(
                [self.process.stdout], [], [], min(1.0, remaining)
            )
            if readable:
                line = self.process.stdout.readline()
                if line:
                    return json.loads(line)
            return_code = self.process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"CUDA MLP worker exited with code {return_code}. stderr={self._stderr_text()}"
                )

    def predict(self, model_path: Path, x_scaled: np.ndarray, batch_size: int) -> np.ndarray:
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("CUDA MLP worker is not running")
        if self.process.poll() is not None:
            raise RuntimeError(
                f"CUDA MLP worker is not alive. stderr={self._stderr_text()}"
            )
        self.counter += 1
        input_path = self.exchange_root / f"request_{self.counter:08d}_input.npy"
        output_path = self.exchange_root / f"request_{self.counter:08d}_output.npy"
        try:
            with input_path.open("wb") as handle:
                np.save(handle, np.ascontiguousarray(x_scaled, dtype=np.float32))
            request = {
                "op": "predict",
                "model_path": str(model_path.resolve()),
                "input_path": str(input_path),
                "output_path": str(output_path),
                "batch_size": int(batch_size),
            }
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            response = self._read_response()
            if response.get("status") != "ok" or response.get("device") != "cuda":
                raise RuntimeError(
                    f"CUDA MLP inference failed without CPU fallback: {response}; "
                    f"stderr={self._stderr_text()}"
                )
            probabilities = np.load(output_path, allow_pickle=False)
            return np.ascontiguousarray(probabilities, dtype=np.float32)
        finally:
            input_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)

    def clear_model_cache(self) -> int:
        if self.process is None or self.process.stdin is None:
            raise RuntimeError("CUDA MLP worker is not running")
        if self.process.poll() is not None:
            raise RuntimeError(
                f"CUDA MLP worker is not alive. stderr={self._stderr_text()}"
            )
        self.process.stdin.write(json.dumps({"op": "clear_model_cache"}) + "\n")
        self.process.stdin.flush()
        response = self._read_response()
        if response.get("status") != "ok" or response.get("device") != "cuda":
            raise RuntimeError(
                f"CUDA MLP cache clear failed: {response}; stderr={self._stderr_text()}"
            )
        if int(response.get("model_cache_size", -1)) != 0:
            raise RuntimeError(f"CUDA MLP cache was not cleared: {response}")
        return int(response.get("cleared_models", 0))

    def close(self) -> None:
        process = self.process
        if process is not None and process.poll() is None:
            try:
                if process.stdin is not None:
                    process.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    process.stdin.flush()
                self._read_response(timeout=10.0)
            except Exception:
                process.terminate()
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10.0)
        try:
            self.stderr_handle.close()
        except Exception:
            pass
        if self.exchange_root.exists():
            shutil.rmtree(self.exchange_root, ignore_errors=True)


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, with_hash: bool) -> dict[str, Any]:
    stat = path.stat()
    return {
        "filename": path.name,
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(path) if with_hash else None,
    }


def read_manifest(model_dir: Path, stage_key: str) -> dict[str, Any]:
    manifest_path = stage_manifest_path(model_dir, stage_key)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Transfer stage is not complete: {manifest_path.name}")
    if manifest.get("selected_combo") != "XGB+MLP":
        raise RuntimeError(
            f"Unexpected selected combo in {manifest_path.name}: {manifest.get('selected_combo')}"
        )
    return manifest


def evenly_spaced_iterations(available: Sequence[int], requested: int | None) -> list[int]:
    ordered = sorted(int(v) for v in available)
    if not ordered:
        raise ValueError("No complete iterations available")
    if requested is None or requested >= len(ordered):
        return ordered
    if requested == 1:
        return [ordered[0]]
    positions = np.linspace(0, len(ordered) - 1, requested)
    selected = [ordered[int(round(pos))] for pos in positions]
    return sorted(dict.fromkeys(selected))


def valid_label_mask(values: Sequence[Any]) -> tuple[np.ndarray, pd.Series]:
    labels = pd.Series(values).astype("string").str.strip()
    invalid = (
        labels.isna()
        | labels.eq("")
        | labels.str.fullmatch(r"(unknown|na|nan)", case=False, na=False)
    )
    return (~invalid).to_numpy(dtype=bool), labels


def load_reference_stage(
    stage: str,
    input_dir: Path | None = None,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    in_root = Path(input_dir) if input_dir is not None else Path(os.environ.get("OUTPUT_DIR", "./outputs"))
    mdl_root = Path(model_dir) if model_dir is not None else in_root
    if stage == "broad":
        path = in_root / "mv1_step02.h5ad"
        adata = ad.read_h5ad(path, backed="r")
        disease = adata.obs["Disease"].astype("string").str.strip()
        ref_mask = ~disease.eq("DLBCL").fillna(False).to_numpy(dtype=bool)
        raw = adata.obs.loc[ref_mask, "GT_Lineage_Broad"].to_numpy()
        valid, clean = valid_label_mask(raw)
        ref_indices = np.flatnonzero(ref_mask)[valid]
        labels = clean[valid].astype(str).to_numpy()
        groups = adata.obs.iloc[ref_indices]["PatientID"].astype("string").to_numpy(dtype=str)
        label_encoder = LabelEncoder().fit(labels)
        y = label_encoder.transform(labels)
        stage_key = "broad"
    elif stage == "tcell_subtype":
        path = in_root / "mv1_step04B_pan_cell.h5ad"
        adata = ad.read_h5ad(path, backed="r")
        disease = adata.obs["Disease"].astype("string")
        ref_mask = (~disease.str.contains("DLBCL", na=False)) & adata.obs[
            "Modeling_Broad"
        ].astype("string").eq("T cells")
        ref_indices = np.flatnonzero(ref_mask.to_numpy(dtype=bool))
        labels = adata.obs.iloc[ref_indices]["GT_Subtype"].astype(str).to_numpy()
        groups = adata.obs.iloc[ref_indices]["PatientID"].astype("string").to_numpy(dtype=str)
        label_encoder = LabelEncoder().fit(labels)
        y = label_encoder.transform(labels)
        stage_key = "T_cells"
    else:
        raise ValueError(stage)

    manifest = read_manifest(mdl_root, stage_key)
    if list(label_encoder.classes_) != list(manifest["classes"]):
        adata.file.close()
        raise RuntimeError(
            f"Class order mismatch for {stage}: reconstructed={list(label_encoder.classes_)} "
            f"manifest={manifest['classes']}"
        )
    feature_names = list(map(str, manifest["feature_names"]))
    var_names = list(map(str, adata.var_names))
    missing = [feature for feature in feature_names if feature not in var_names]
    if missing:
        adata.file.close()
        raise KeyError(f"Missing CODEX features in {path.name}: {missing}")
    feature_idx = np.asarray([var_names.index(feature) for feature in feature_names], dtype=int)
    return {
        "stage": stage,
        "stage_key": stage_key,
        "path": path,
        "model_dir": mdl_root,
        "adata": adata,
        "ref_indices": ref_indices,
        "labels": labels,
        "y": y,
        "groups": groups,
        "classes": list(label_encoder.classes_),
        "feature_names": feature_names,
        "feature_idx": feature_idx,
        "manifest": manifest,
    }


def read_backed_rows(
    adata: ad.AnnData,
    rows: np.ndarray,
    feature_idx: np.ndarray,
) -> np.ndarray:
    rows = np.asarray(rows, dtype=int)
    order = np.argsort(rows)
    sorted_rows = rows[order]
    matrix = adata.X[sorted_rows]
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=np.float32)[:, feature_idx]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return np.ascontiguousarray(matrix[inverse], dtype=np.float32)


def reconstruct_split(
    reference: dict[str, Any],
    iteration: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=CV_TEST_SIZE,
        random_state=RANDOM_SEED + iteration - 1,
    )
    train_idx, validation_idx = next(
        splitter.split(
            np.zeros(len(reference["y"])),
            reference["y"],
            groups=reference["groups"],
        )
    )
    meta_path = iteration_artifact_path(
        reference["model_dir"], reference["stage_key"], iteration, "iteration.json"
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    observed = {
        "train_n": int(len(train_idx)),
        "validation_n": int(len(validation_idx)),
        "train_patient_n": int(pd.Series(reference["groups"][train_idx]).nunique()),
        "validation_patient_n": int(pd.Series(reference["groups"][validation_idx]).nunique()),
    }
    for key, value in observed.items():
        expected = meta.get(key)
        if expected is not None and int(expected) != value:
            raise RuntimeError(
                f"Split reconstruction mismatch: stage={reference['stage']} iter={iteration} "
                f"{key} observed={value} expected={expected}"
            )
    if set(reference["groups"][train_idx]) & set(reference["groups"][validation_idx]):
        raise RuntimeError(
            f"Train/validation group overlap: {reference['stage']} iter={iteration}"
        )
    return train_idx, validation_idx, {**meta, **observed}


def stratified_cap(
    indices: np.ndarray,
    y: np.ndarray,
    cap: int,
    rng: np.random.Generator,
) -> np.ndarray:
    selected: list[int] = []
    for label in np.unique(y[indices]):
        label_idx = indices[y[indices] == label]
        if len(label_idx) > cap:
            label_idx = np.sort(rng.choice(label_idx, size=cap, replace=False))
        selected.extend(map(int, label_idx))
    return np.asarray(sorted(selected), dtype=int)


def balanced_multiclass_loss(
    y: np.ndarray,
    probabilities: np.ndarray,
    n_classes: int,
) -> float:
    counts = np.bincount(y, minlength=n_classes).astype(float)
    sample_weight = np.asarray([1.0 / counts[label] for label in y], dtype=float)
    return float(
        log_loss(y, probabilities, labels=np.arange(n_classes), sample_weight=sample_weight)
    )


def predict_iteration_model(
    model_dir: Path,
    stage_key: str,
    iteration: int,
    model_key: str,
    x_raw: np.ndarray,
    n_classes: int,
    device: torch.device,
    batch_size: int,
    xgb_cache: dict[tuple[str, int], xgb.XGBClassifier] | None = None,
    mlp_worker: CudaMLPWorker | None = None,
) -> tuple[np.ndarray, torch.device]:
    scaler = joblib.load(iteration_artifact_path(model_dir, stage_key, iteration, "scaler.joblib"))
    x_scaled = np.ascontiguousarray(scaler.transform(x_raw), dtype=np.float32)
    if model_key == "XGB":
        cache_key = (stage_key, int(iteration))
        model = xgb_cache.get(cache_key) if xgb_cache is not None else None
        if model is None:
            model = xgb.XGBClassifier()
            model.load_model(
                str(iteration_artifact_path(model_dir, stage_key, iteration, "xgb_model.json"))
            )
            if xgb_cache is not None:
                xgb_cache[cache_key] = model
        probabilities = _align_probability_columns(
            model.predict_proba(x_scaled), getattr(model, "classes_", None), n_classes
        )
        return probabilities, device
    if model_key == "MLP":
        mlp_path = iteration_artifact_path(model_dir, stage_key, iteration, "mlp_model.pt")
        if device.type == "cuda":
            if mlp_worker is None:
                raise RuntimeError("CUDA was requested but the isolated MLP worker is unavailable")
            raw = mlp_worker.predict(mlp_path, x_scaled, batch_size)
            return _align_probability_columns(raw, None, n_classes), device
        raw, used_device = _predict_mlp(
            mlp_path,
            x_scaled,
            device=device,
            batch_size=batch_size,
        )
        return _align_probability_columns(raw, None, n_classes), used_device
    raise ValueError(model_key)


def permutation_stack(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n_cells, n_features = x.shape
    stacked = np.tile(x, (n_features, 1))
    for feature_idx in range(n_features):
        start = feature_idx * n_cells
        stop = start + n_cells
        stacked[start:stop, feature_idx] = rng.permutation(x[:, feature_idx])
    return np.ascontiguousarray(stacked, dtype=np.float32)


def bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    samples = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return mean_val, float(lo), float(hi)


# ── Frozen XGB+MLP DLBCL marker-response (ALE) workflow ────────────────────
ITERATIONS = tuple(range(1, 101))
FEATURE_COUNT = 50
QUANTILE_BINS = 10
CONSISTENCY_THRESHOLD = 0.80
ZERO_TOLERANCE = 1e-12
CELL_CHUNK_SIZE = 500_000
INFERENCE_BATCH_SIZE = 8_192
GZIP_COMPRESSION = {"method": "gzip", "compresslevel": 6, "mtime": 0}


@dataclass(frozen=True)
class ExecutionProfile:
    name: str
    features_per_request: int
    cell_chunk_size: int = CELL_CHUNK_SIZE
    inference_batch_size: int = INFERENCE_BATCH_SIZE


PROFILES = {
    "exact": ExecutionProfile(name="exact", features_per_request=1),
    "fast": ExecutionProfile(name="fast", features_per_request=25),
}


@dataclass(frozen=True)
class FrozenResponseStage:
    stage_key: str
    model_stage_key: str
    lineage: str
    checkpoint_path: Path
    model_dir: Path
    pfi_dir: Path
    pfi_prefix: str
    output_dir: Path
    route_column: str | None
    route_value: str | None
    saved_prediction_column: str
    expected_classes: tuple[str, ...]
    feature_count: int = FEATURE_COUNT


@dataclass(frozen=True)
class ResponseRunConfig:
    workflow: str
    output_prefix: str
    stages: tuple[FrozenResponseStage, ...]
    execution_profile: str = "fast"
    quantile_bins: int = QUANTILE_BINS
    consistency_threshold: float = CONSISTENCY_THRESHOLD
    zero_tolerance: float = ZERO_TOLERANCE
    random_seed: int = 42
    iterations: tuple[int, ...] = ITERATIONS
    allow_cpu_fallback: bool = False


@dataclass(frozen=True)
class FeatureSupport:
    feature: str
    feature_position: int
    edges: np.ndarray
    bin_codes: np.ndarray
    patient_bin_counts: np.ndarray
    q10: float
    q90: float
    central_bin_mask: np.ndarray
    constant_or_flat_support: bool


def _setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"dlbcl_marker_response_{name}")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    return logger


def _available_memory_bytes() -> int:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0
    values: dict[str, int] = {}
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(":")
        if value:
            values[key] = int(value.strip().split()[0]) * 1024
    return int(values.get("MemAvailable", 0))


def memory_plan(
    n_cells: int,
    n_features: int,
    n_classes: int,
    profile: ExecutionProfile,
) -> dict[str, Any]:
    chunk_cells = min(int(n_cells), profile.cell_chunk_size)
    scenario_rows = 2 * profile.features_per_request * chunk_cells
    feature_matrix_bytes = scenario_rows * n_features * 4
    probability_bytes = scenario_rows * n_classes * (4 + 4 + 8)
    estimated_peak = int(feature_matrix_bytes * 4.5 + probability_bytes * 1.5)
    available = _available_memory_bytes()
    return {
        "profile": profile.name,
        "eligible_cells": int(n_cells),
        "cell_chunk_size": int(chunk_cells),
        "features_per_request": int(profile.features_per_request),
        "scenario_rows_per_request": int(scenario_rows),
        "inference_batch_size": int(profile.inference_batch_size),
        "estimated_peak_host_bytes": estimated_peak,
        "estimated_peak_host_gib": estimated_peak / (1024**3),
        "available_host_bytes": available,
        "available_host_gib": available / (1024**3) if available else None,
        "passes_50_percent_available_memory_guard": bool(
            not available or estimated_peak <= available * 0.50
        ),
    }


def _manifest_and_class_reorder(
    stage: FrozenResponseStage,
    iterations: Sequence[int] = ITERATIONS,
) -> tuple[dict[str, Any], np.ndarray]:
    """Validate flat stage manifest and return (manifest, column_reorder_indices).

    Maps model output columns from manifest['classes'] (LabelEncoder order)
    to stage.expected_classes (reported order) without modifying class labels.
    """
    target_iterations = tuple(int(i) for i in iterations)
    manifest_path = stage_manifest_path(stage.model_dir, stage.model_stage_key)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path.name)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Incomplete frozen model package: {manifest_path.name}")
    if manifest.get("selected_combo") != "XGB+MLP":
        raise RuntimeError(f"Expected XGB+MLP package: {manifest_path.name}")
    if int(manifest.get("selected_iterations", -1)) != len(target_iterations):
        raise RuntimeError(
            f"Expected exactly {len(target_iterations)} selected iterations: {manifest_path.name}"
        )

    manifest_classes = tuple(map(str, manifest.get("classes", [])))
    if len(manifest_classes) != len(stage.expected_classes) or set(manifest_classes) != set(
        stage.expected_classes
    ):
        raise RuntimeError(
            f"Class set mismatch for {stage.stage_key}: "
            f"manifest={manifest_classes} != expected={stage.expected_classes}"
        )
    reorder_idx = np.asarray(
        [manifest_classes.index(cls) for cls in stage.expected_classes], dtype=int
    )

    features = tuple(map(str, manifest.get("feature_names", [])))
    if len(features) != stage.feature_count or len(set(features)) != stage.feature_count:
        raise RuntimeError(
            f"Expected {stage.feature_count} unique features for {stage.stage_key}"
        )
    available = set(map(int, manifest["available_iterations"]["XGB"]))
    available &= set(map(int, manifest["available_iterations"]["MLP"]))
    available &= set(map(int, manifest.get("scaler_iterations", [])))
    target_set = set(target_iterations)
    if tuple(sorted(value for value in available if value in target_set)) != target_iterations:
        raise RuntimeError(f"Incomplete scaler/XGB/MLP iteration set for {stage.model_stage_key}")
    for iteration in target_iterations:
        for artifact in ("iteration.json", "scaler.joblib", "xgb_model.json", "mlp_model.pt"):
            artifact_path = iteration_artifact_path(
                stage.model_dir, stage.model_stage_key, iteration, artifact
            )
            if not artifact_path.is_file():
                raise FileNotFoundError(artifact_path.name)
    return manifest, reorder_idx


def _source_tables(stage: FrozenResponseStage) -> tuple[Path, Path, Path]:
    prefix = stage.pfi_prefix
    manifest_path = stage.pfi_dir / f"{prefix}__pfi_run.json"
    importance_path = stage.pfi_dir / f"{prefix}__class_feature_joint_importance_summary.csv"
    frequency_path = stage.pfi_dir / f"{prefix}__paired_iteration_top20_attribution_frequency.csv"
    for path in (manifest_path, importance_path, frequency_path):
        if not path.is_file() or path.stat().st_size <= 0:
            raise FileNotFoundError(path.name)
    source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("status") != "complete" or source_manifest.get("input_unchanged") is not True:
        raise RuntimeError(f"Source attribution run is not complete and immutable: {manifest_path.name}")
    return manifest_path, importance_path, frequency_path


def _verify_canonical_inputs(
    stage: FrozenResponseStage,
    iterations: Sequence[int] = ITERATIONS,
) -> pd.DataFrame:
    """Verify PFI output hashes (fail-closed) and read-only checkpoint/model inputs."""
    pfi_manifest_path, _, _ = _source_tables(stage)
    pfi_manifest = json.loads(pfi_manifest_path.read_text(encoding="utf-8"))
    output_file_hashes = pfi_manifest.get("output_file_hashes")
    pfi_csv_names = (
        f"{stage.pfi_prefix}__selected_read_only_input_audit.csv",
        f"{stage.pfi_prefix}__class_feature_joint_importance_summary.csv",
        f"{stage.pfi_prefix}__paired_iteration_top20_attribution_frequency.csv",
        f"{stage.pfi_prefix}__paired_iteration_vs_ensemble_reconciliation.csv",
    )
    if not isinstance(output_file_hashes, dict) or not output_file_hashes:
        raise RuntimeError(
            f"Missing required output_file_hashes in {pfi_manifest_path.name}"
        )

    verified_pfi_records: dict[str, dict[str, Any]] = {}
    for csv_name in pfi_csv_names:
        entry = output_file_hashes.get(csv_name)
        if not isinstance(entry, dict) or "size" not in entry or "sha256" not in entry:
            raise RuntimeError(
                f"Missing output_file_hashes entry for {csv_name} in {pfi_manifest_path.name}"
            )
        candidate = stage.pfi_dir / csv_name
        if not candidate.is_file():
            raise RuntimeError(f"Missing PFI output file listed in manifest: {csv_name}")
        stat = candidate.stat()
        if int(stat.st_size) != int(entry["size"]):
            raise RuntimeError(
                f"PFI output size mismatch for {csv_name}: "
                f"observed={stat.st_size}, expected={int(entry['size'])}"
            )
        observed_hash = sha256_file(candidate)
        if observed_hash != str(entry["sha256"]):
            raise RuntimeError(f"PFI output SHA-256 mismatch for {csv_name}")
        verified_pfi_records[csv_name] = {
            "stage": stage.stage_key,
            "filename": candidate.name,
            "resolved_path": str(candidate),
            "size": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
            "sha256": observed_hash,
            "verified": True,
        }

    audit_path = stage.pfi_dir / f"{stage.pfi_prefix}__selected_read_only_input_audit.csv"
    audit = pd.read_csv(audit_path)
    name_col = "filename" if "filename" in audit.columns else "path"
    required = {name_col, "size", "sha256"}
    if not required.issubset(audit.columns):
        raise RuntimeError(f"Malformed input audit: {audit_path.name}")
    if audit.empty:
        raise RuntimeError(f"Empty input audit: {audit_path.name}")

    required_audited_paths: dict[str, Path] = {
        stage.checkpoint_path.name: stage.checkpoint_path,
        stage_manifest_path(stage.model_dir, stage.model_stage_key).name: stage_manifest_path(
            stage.model_dir, stage.model_stage_key
        ),
    }
    for iteration in iterations:
        for artifact in ("iteration.json", "scaler.joblib", "xgb_model.json", "mlp_model.pt"):
            ap = iteration_artifact_path(stage.model_dir, stage.model_stage_key, iteration, artifact)
            required_audited_paths[ap.name] = ap

    seen: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    for row in audit.itertuples(index=False):
        raw_name = Path(str(getattr(row, name_col))).name
        if raw_name not in required_audited_paths:
            continue
        seen[raw_name] = seen.get(raw_name, 0) + 1
        if seen[raw_name] > 1:
            raise RuntimeError(f"Duplicate entry in input audit for {stage.stage_key}: {raw_name}")
        candidate = required_audited_paths[raw_name]
        if not candidate.is_file():
            raise FileNotFoundError(candidate.name)
        stat = candidate.stat()
        expected_size = int(row.size)
        if int(stat.st_size) != expected_size:
            raise RuntimeError(
                f"Read-only input size mismatch for {candidate.name}: "
                f"observed={stat.st_size}, expected={expected_size}"
            )
        observed_hash = sha256_file(candidate)
        if observed_hash != str(row.sha256):
            raise RuntimeError(f"Read-only input hash mismatch: {candidate.name}")
        records.append(
            {
                "stage": stage.stage_key,
                "filename": candidate.name,
                "resolved_path": str(candidate),
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": observed_hash,
                "verified": True,
            }
        )

    missing = sorted(set(required_audited_paths) - set(seen))
    if missing:
        raise RuntimeError(
            f"Input audit for {stage.stage_key} is missing {len(missing)} required files "
            f"(first 5: {missing[:5]})"
        )

    manifest_stat = pfi_manifest_path.stat()
    records.append(
        {
            "stage": stage.stage_key,
            "filename": pfi_manifest_path.name,
            "resolved_path": str(pfi_manifest_path),
            "size": int(manifest_stat.st_size),
            "mtime_ns": int(manifest_stat.st_mtime_ns),
            "sha256": sha256_file(pfi_manifest_path),
            "verified": True,
        }
    )
    for csv_name in pfi_csv_names:
        records.append(verified_pfi_records[csv_name])
    return pd.DataFrame(records)


def _read_stage_cells(
    stage: FrozenResponseStage,
    features: Sequence[str],
) -> tuple[ad.AnnData, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if not stage.checkpoint_path.is_file():
        raise FileNotFoundError(stage.checkpoint_path.name)
    adata = ad.read_h5ad(stage.checkpoint_path, backed="r")
    required_obs = {"Disease", "PatientID", stage.saved_prediction_column}
    if stage.route_column is not None:
        required_obs.add(stage.route_column)
    missing_obs = sorted(required_obs - set(adata.obs.columns))
    if missing_obs:
        adata.file.close()
        raise KeyError(f"Missing obs columns in {stage.checkpoint_path.name}: {missing_obs}")
    disease = adata.obs["Disease"].astype("string").str.strip()
    exact_dlbcl = disease.eq("DLBCL")
    contains_dlbcl = disease.str.contains("DLBCL", na=False)
    if not np.array_equal(
        np.flatnonzero(exact_dlbcl.to_numpy(dtype=bool)),
        np.flatnonzero(contains_dlbcl.to_numpy(dtype=bool)),
    ):
        adata.file.close()
        raise RuntimeError(
            "Disease exact-equality and legacy contains('DLBCL') masks differ"
        )
    mask = exact_dlbcl
    if stage.route_column is not None:
        mask = mask & adata.obs[stage.route_column].astype("string").eq(stage.route_value)
    selected_idx = np.flatnonzero(mask.to_numpy(dtype=bool))
    if not len(selected_idx):
        adata.file.close()
        raise RuntimeError(f"No eligible DLBCL cells for {stage.stage_key}")
    var_names = list(map(str, adata.var_names))
    missing_features = [feature for feature in features if feature not in var_names]
    if missing_features:
        adata.file.close()
        raise KeyError(f"Missing frozen features for {stage.stage_key}: {missing_features}")
    feature_idx = np.asarray([var_names.index(feature) for feature in features], dtype=int)
    backed_matrix = adata.X
    full_matrix_bytes = int(
        np.prod(backed_matrix.shape, dtype=np.int64)
        * np.dtype(getattr(backed_matrix, "dtype", np.float32)).itemsize
    )
    use_full_sequential_read = bool(
        len(selected_idx) >= 50_000
        and not sp.issparse(backed_matrix)
        and full_matrix_bytes <= int(0.25 * _available_memory_bytes())
    )
    if use_full_sequential_read:
        full_matrix = np.asarray(backed_matrix[:], dtype=np.float32)
        selected_matrix = np.asarray(full_matrix[selected_idx], dtype=np.float32)
        x_raw = np.ascontiguousarray(selected_matrix[:, feature_idx], dtype=np.float32)
        del selected_matrix, full_matrix
        matrix_read_strategy = "full_dense_sequential_then_memory_row_selection"
    else:
        x_raw = read_backed_rows(adata, selected_idx, feature_idx)
        matrix_read_strategy = "backed_selected_row_read"
    patients = (
        adata.obs.iloc[selected_idx]["PatientID"].astype("string").to_numpy(dtype=str)
    )
    saved_prediction = (
        adata.obs.iloc[selected_idx][stage.saved_prediction_column]
        .astype("string")
        .to_numpy(dtype=str)
    )
    audit = {
        "stage": stage.stage_key,
        "lineage": stage.lineage,
        "checkpoint": stage.checkpoint_path.name,
        "total_checkpoint_cells": int(adata.n_obs),
        "eligible_dlbcl_cells": int(len(selected_idx)),
        "patients": int(pd.Series(patients).nunique()),
        "route_column": stage.route_column,
        "route_value": stage.route_value,
        "saved_prediction_column": stage.saved_prediction_column,
        "exact_equals_contains_dlbcl_mask": True,
        "matrix_read_strategy": matrix_read_strategy,
        "full_matrix_bytes": full_matrix_bytes,
    }
    return adata, x_raw, patients, saved_prediction, audit


def _feature_supports(
    features: Sequence[str],
    x_raw: np.ndarray,
    patient_codes: np.ndarray,
    n_patients: int,
    quantile_bins: int,
    zero_tolerance: float,
) -> list[FeatureSupport]:
    quantiles = np.linspace(0.0, 1.0, quantile_bins + 1)
    supports: list[FeatureSupport] = []
    for feature_position, feature in enumerate(features):
        values = np.asarray(x_raw[:, feature_position], dtype=np.float64)
        raw_edges = np.quantile(values, quantiles, method="linear")
        edges = np.unique(raw_edges)
        q10 = float(np.quantile(values, 0.10, method="linear"))
        q90 = float(np.quantile(values, 0.90, method="linear"))
        constant = len(edges) < 2 or abs(q90 - q10) <= zero_tolerance
        if len(edges) < 2:
            edges = np.asarray([float(values[0]), float(values[0])], dtype=np.float64)
            bin_codes = np.zeros(len(values), dtype=np.int16)
            central_mask = np.asarray([False], dtype=bool)
        else:
            bin_codes = np.searchsorted(edges, values, side="right") - 1
            bin_codes = np.clip(bin_codes, 0, len(edges) - 2).astype(np.int16)
            central_mask = (
                (edges[:-1] >= q10 - zero_tolerance)
                & (edges[1:] <= q90 + zero_tolerance)
            )
            if not central_mask.any():
                constant = True
        n_bins = len(edges) - 1
        combined = patient_codes.astype(np.int64) * n_bins + bin_codes.astype(np.int64)
        counts = np.bincount(combined, minlength=n_patients * n_bins).reshape(
            n_patients, n_bins
        )
        supports.append(
            FeatureSupport(
                feature=str(feature),
                feature_position=int(feature_position),
                edges=np.asarray(edges, dtype=np.float64),
                bin_codes=bin_codes,
                patient_bin_counts=counts.astype(np.int64),
                q10=q10,
                q90=q90,
                central_bin_mask=central_mask,
                constant_or_flat_support=bool(constant),
            )
        )
    return supports


def _support_table(
    stage: FrozenResponseStage,
    supports: Sequence[FeatureSupport],
    patient_order: Sequence[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for support in supports:
        for bin_position in range(len(support.edges) - 1):
            counts = support.patient_bin_counts[:, bin_position]
            rows.append(
                {
                    "stage": stage.stage_key,
                    "lineage": stage.lineage,
                    "feature": support.feature,
                    "feature_position": support.feature_position,
                    "bin": int(bin_position),
                    "lower_raw_value": float(support.edges[bin_position]),
                    "upper_raw_value": float(support.edges[bin_position + 1]),
                    "q10_raw_value": support.q10,
                    "q90_raw_value": support.q90,
                    "inside_q10_q90_contrast": bool(support.central_bin_mask[bin_position]),
                    "n_cells": int(counts.sum()),
                    "n_patients": int(np.count_nonzero(counts)),
                    "patient_count_total": int(len(patient_order)),
                    "constant_or_flat_support": support.constant_or_flat_support,
                }
            )
    return pd.DataFrame(rows)


def _load_iteration_pair(
    stage: FrozenResponseStage,
    iteration: int,
) -> tuple[Any, xgb.XGBClassifier, Path]:
    scaler = joblib.load(
        iteration_artifact_path(stage.model_dir, stage.model_stage_key, iteration, "scaler.joblib")
    )
    model = xgb.XGBClassifier(device="cpu")
    model.load_model(
        str(iteration_artifact_path(stage.model_dir, stage.model_stage_key, iteration, "xgb_model.json"))
    )
    model.get_booster().set_param({"device": "cpu"})
    mlp_path = iteration_artifact_path(
        stage.model_dir, stage.model_stage_key, iteration, "mlp_model.pt"
    )
    return scaler, model, mlp_path


def _pair_probabilities(
    scaler: Any,
    xgb_model: xgb.XGBClassifier,
    mlp_path: Path,
    x_raw: np.ndarray,
    n_classes: int,
    worker: Any,
    batch_size: int,
    overlap_pool: ThreadPoolExecutor,
    scenario_feature_count: int = 1,
    class_reorder_idx: np.ndarray | None = None,
    return_sum: bool = False,
) -> np.ndarray:
    if scenario_feature_count < 1 or len(x_raw) % scenario_feature_count:
        raise ValueError(
            "scenario_feature_count must evenly partition the stacked scenario rows"
        )
    x_scaled = np.ascontiguousarray(scaler.transform(x_raw), dtype=np.float32)
    rows_per_feature = len(x_scaled) // scenario_feature_count

    def predict_mlp_with_exact_boundaries() -> np.ndarray:
        segments = []
        for feature_position in range(scenario_feature_count):
            start = feature_position * rows_per_feature
            stop = start + rows_per_feature
            segments.append(worker.predict(mlp_path, x_scaled[start:stop], batch_size))
        return np.concatenate(segments, axis=0)

    mlp_future = overlap_pool.submit(predict_mlp_with_exact_boundaries)
    xgb_probability = _align_probability_columns(
        xgb_model.predict_proba(x_scaled),
        getattr(xgb_model, "classes_", None),
        n_classes,
    )
    mlp_probability = _align_probability_columns(
        mlp_future.result(), None, n_classes
    )
    pair_sum = np.asarray(xgb_probability, dtype=np.float64) + np.asarray(
        mlp_probability, dtype=np.float64
    )
    combined = pair_sum if return_sum else pair_sum / 2.0
    if class_reorder_idx is not None:
        combined = combined[:, class_reorder_idx]
    return combined


def _scenario_stack(
    x_chunk: np.ndarray,
    supports: Sequence[FeatureSupport],
    cell_start: int,
    cell_stop: int,
) -> np.ndarray:
    n_cells = cell_stop - cell_start
    stacked = np.tile(x_chunk, (2 * len(supports), 1))
    for local_position, support in enumerate(supports):
        codes = support.bin_codes[cell_start:cell_stop]
        lower = support.edges[codes]
        upper = support.edges[codes + 1]
        lower_block = stacked[
            (2 * local_position) * n_cells : (2 * local_position + 1) * n_cells
        ]
        upper_block = stacked[
            (2 * local_position + 1) * n_cells : (2 * local_position + 2) * n_cells
        ]
        lower_block[:, support.feature_position] = lower
        upper_block[:, support.feature_position] = upper
    return np.ascontiguousarray(stacked, dtype=np.float32)


def _patient_bin_means(
    sums: np.ndarray,
    support: FeatureSupport,
) -> np.ndarray:
    counts = support.patient_bin_counts
    return np.divide(
        sums,
        counts[:, :, None],
        out=np.full_like(sums, np.nan, dtype=np.float64),
        where=counts[:, :, None] > 0,
    )


def _patient_equal_bin_effect(patient_bin_mean: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.nanmean(patient_bin_mean, axis=0)


def _centered_ale(bin_effect: np.ndarray, bin_counts: np.ndarray) -> np.ndarray:
    edge_values = np.vstack(
        [
            np.zeros((1, bin_effect.shape[1]), dtype=np.float64),
            np.cumsum(bin_effect, axis=0),
        ]
    )
    midpoint_values = (edge_values[:-1] + edge_values[1:]) / 2.0
    weights = np.asarray(bin_counts, dtype=np.float64)
    if weights.sum() <= 0:
        return midpoint_values
    center = np.sum(midpoint_values * weights[:, None], axis=0) / weights.sum()
    return midpoint_values - center[None, :]


def _direction_symbol(
    mean_response: float,
    pair_consistency: float,
    support_concordance: float,
    threshold: float,
    tolerance: float,
) -> tuple[str, str, float, float]:
    if abs(mean_response) <= tolerance:
        return "±", "flat_or_ambiguous", 0.0, 0.45
    consistency = min(pair_consistency, support_concordance)
    alpha = float(np.clip(0.45 + 0.50 * (consistency - 0.80) / 0.20, 0.45, 0.95))
    if pair_consistency < threshold or support_concordance < threshold:
        return "±", "nonmonotonic_or_pair_unstable", consistency, alpha
    if mean_response > 0:
        return "+", "higher_marker_increases_probability", consistency, alpha
    return "−", "higher_marker_decreases_probability", consistency, alpha


def _source_join(
    stage: FrozenResponseStage,
    response_summary: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest_path, importance_path, frequency_path = _source_tables(stage)
    importance = pd.read_csv(importance_path)
    frequency = pd.read_csv(frequency_path)
    keys = ["stage", "lineage", "class", "feature"]
    importance_columns = keys + [
        "signed_probability_drop_in_baseline_class",
        "class_normalized_importance",
        "class_normalized_importance_percent",
        "rank_within_class",
    ]
    frequency_columns = keys + [
        "positive_top_k_count",
        "positive_top_k_attribution_frequency",
        "positive_top_k_attribution_frequency_percent",
        "n_iterations",
        "top_k",
    ]
    joined = response_summary.merge(
        importance[importance_columns], on=keys, how="left", validate="one_to_one"
    ).merge(
        frequency[frequency_columns].rename(
            columns={
                "n_iterations": "importance_frequency_n_iterations",
                "top_k": "importance_frequency_top_k",
            }
        ),
        on=keys,
        how="left",
        validate="one_to_one",
    )
    required = [
        "class_normalized_importance_percent",
        "positive_top_k_attribution_frequency_percent",
    ]
    joined["source_join_complete"] = ~joined[required].isna().any(axis=1)
    audit = joined[keys + ["source_join_complete"]].copy()
    if not bool(audit["source_join_complete"].all()):
        raise RuntimeError(
            f"ALE response did not key-join to pinned importance/frequency for {stage.stage_key}"
        )
    joined["importance_source_manifest"] = manifest_path.name
    joined["response_scope"] = "all eligible DLBCL cells in the stage routing cohort"
    joined["importance_scope"] = "fixed baseline-predicted class cells"
    return joined, audit


def synthetic_exact_fast_smoke() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    n_cells, n_features, n_classes = 37, 30, 3
    x_raw = rng.normal(size=(n_cells, n_features)).astype(np.float32)
    patients = np.asarray(["P1", "P2", "P3", "P4"] * 10)[:n_cells]
    patient_order = sorted(pd.unique(patients))
    patient_lookup = {patient: index for index, patient in enumerate(patient_order)}
    patient_codes = np.asarray([patient_lookup[value] for value in patients], dtype=np.int16)
    supports = _feature_supports(
        [f"F{index}" for index in range(n_features)],
        x_raw,
        patient_codes,
        len(patient_order),
        quantile_bins=5,
        zero_tolerance=ZERO_TOLERANCE,
    )

    def fake_predict(stacked: np.ndarray) -> np.ndarray:
        logits = np.stack(
            [
                stacked[:, 0] - stacked[:, 1],
                stacked[:, 2] + 0.2 * stacked[:, 3],
                stacked[:, 4],
            ],
            axis=1,
        )
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float64)
        return exp / exp.sum(axis=1, keepdims=True)

    def reduce(feature_group_size: int) -> np.ndarray:
        result = np.zeros((n_features, len(patient_order), 5, n_classes), dtype=np.float64)
        for cell_start in range(0, n_cells, 11):
            cell_stop = min(cell_start + 11, n_cells)
            x_chunk = x_raw[cell_start:cell_stop]
            for feature_start in range(0, n_features, feature_group_size):
                group = supports[feature_start : feature_start + feature_group_size]
                stack = _scenario_stack(x_chunk, group, cell_start, cell_stop)
                probability = fake_predict(stack).reshape(
                    len(group), 2, cell_stop - cell_start, n_classes
                )
                delta = probability[:, 1] - probability[:, 0]
                for local_position, support in enumerate(group):
                    codes = (
                        patient_codes[cell_start:cell_stop].astype(np.int64) * 5
                        + support.bin_codes[cell_start:cell_stop].astype(np.int64)
                    )
                    flat = result[support.feature_position].reshape(-1, n_classes)
                    np.add.at(flat, codes, delta[local_position])
        return result

    exact = reduce(1)
    fast_features_per_request = min(PROFILES["fast"].features_per_request, n_features)
    fast = reduce(fast_features_per_request)
    return {
        "status": "pass" if np.array_equal(exact, fast) else "fail",
        "array_equal": bool(np.array_equal(exact, fast)),
        "max_absolute_difference": float(np.max(np.abs(exact - fast))),
        "exact_features_per_request": 1,
        "fast_features_per_request": fast_features_per_request,
        "cell_chunk_order_identical": True,
    }


def _stage_response(
    stage: FrozenResponseStage,
    config: ResponseRunConfig,
    profile: ExecutionProfile,
    worker: Any,
    overlap_pool: ThreadPoolExecutor,
    patient_writer: csv.DictWriter,
    logger: logging.Logger,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    manifest, class_reorder_idx = _manifest_and_class_reorder(stage, iterations=config.iterations)
    features = list(map(str, manifest["feature_names"]))
    classes = list(stage.expected_classes)
    adata, x_raw, patients, saved_prediction, stage_audit = _read_stage_cells(
        stage, features
    )
    try:
        patient_order = [str(value) for value in sorted(pd.unique(patients))]
        patient_lookup = {patient: index for index, patient in enumerate(patient_order)}
        patient_codes = np.asarray(
            [patient_lookup[str(value)] for value in patients], dtype=np.int16
        )
        supports = _feature_supports(
            features,
            x_raw,
            patient_codes,
            len(patient_order),
            config.quantile_bins,
            config.zero_tolerance,
        )
        support_table = _support_table(stage, supports, patient_order)
        n_cells = len(x_raw)
        n_classes = len(classes)
        plan = memory_plan(n_cells, len(features), n_classes, profile)
        if not plan["passes_50_percent_available_memory_guard"]:
            raise MemoryError(f"Memory guard failed for {stage.stage_key}: {plan}")
        logger.info(
            "%s: %d cells, %d patients, %d classes, %d features; %s profile, %d features/request",
            stage.lineage,
            n_cells,
            len(patient_order),
            n_classes,
            len(features),
            profile.name,
            profile.features_per_request,
        )

        pair_rows: list[dict[str, Any]] = []
        curve_rows: list[dict[str, Any]] = []
        manifest_classes = list(map(str, manifest["classes"]))
        baseline_sum_encoder = np.zeros((n_cells, n_classes), dtype=np.float64)
        for iteration in config.iterations:
            scaler, xgb_model, mlp_path = _load_iteration_pair(stage, iteration)
            # Accumulate baseline in LabelEncoder (manifest['classes']) column order
            # so tie-breaking in argmax matches original training/prediction order.
            baseline_sum_encoder += _pair_probabilities(
                scaler,
                xgb_model,
                mlp_path,
                x_raw,
                n_classes,
                worker,
                profile.inference_batch_size,
                overlap_pool,
                class_reorder_idx=None,
                return_sum=True,
            )
            feature_sums = [
                np.zeros(
                    (len(patient_order), len(support.edges) - 1, n_classes),
                    dtype=np.float64,
                )
                for support in supports
            ]
            for cell_start in range(0, n_cells, profile.cell_chunk_size):
                cell_stop = min(cell_start + profile.cell_chunk_size, n_cells)
                x_chunk = x_raw[cell_start:cell_stop]
                for feature_start in range(0, len(features), profile.features_per_request):
                    feature_group = supports[
                        feature_start : feature_start + profile.features_per_request
                    ]
                    stacked = _scenario_stack(x_chunk, feature_group, cell_start, cell_stop)
                    probability = _pair_probabilities(
                        scaler,
                        xgb_model,
                        mlp_path,
                        stacked,
                        n_classes,
                        worker,
                        profile.inference_batch_size,
                        overlap_pool,
                        scenario_feature_count=len(feature_group),
                        class_reorder_idx=class_reorder_idx,
                    ).reshape(len(feature_group), 2, cell_stop - cell_start, n_classes)
                    delta = probability[:, 1] - probability[:, 0]
                    for local_position, support in enumerate(feature_group):
                        n_bins = len(support.edges) - 1
                        group_codes = (
                            patient_codes[cell_start:cell_stop].astype(np.int64) * n_bins
                            + support.bin_codes[cell_start:cell_stop].astype(np.int64)
                        )
                        flat = feature_sums[support.feature_position].reshape(-1, n_classes)
                        np.add.at(flat, group_codes, delta[local_position])

            for support in supports:
                patient_bin_mean = _patient_bin_means(
                    feature_sums[support.feature_position], support
                )
                bin_effect = _patient_equal_bin_effect(patient_bin_mean)
                total_bin_counts = support.patient_bin_counts.sum(axis=0)
                ale_curve = _centered_ale(bin_effect, total_bin_counts)
                central = support.central_bin_mask
                response = (
                    np.sum(bin_effect[central], axis=0)
                    if central.any() and not support.constant_or_flat_support
                    else np.zeros(n_classes, dtype=np.float64)
                )
                for patient_position, patient in enumerate(patient_order):
                    for bin_position in range(len(support.edges) - 1):
                        count = int(support.patient_bin_counts[patient_position, bin_position])
                        for class_position, class_name in enumerate(classes):
                            value = patient_bin_mean[
                                patient_position, bin_position, class_position
                            ]
                            patient_writer.writerow(
                                {
                                    "stage": stage.stage_key,
                                    "lineage": stage.lineage,
                                    "iteration": iteration,
                                    "patient": patient,
                                    "class": class_name,
                                    "feature": support.feature,
                                    "feature_position": support.feature_position,
                                    "bin": bin_position,
                                    "lower_raw_value": support.edges[bin_position],
                                    "upper_raw_value": support.edges[bin_position + 1],
                                    "n_cells": count,
                                    "local_probability_change": value if np.isfinite(value) else "",
                                }
                            )
                for bin_position in range(len(support.edges) - 1):
                    for class_position, class_name in enumerate(classes):
                        curve_rows.append(
                            {
                                "stage": stage.stage_key,
                                "lineage": stage.lineage,
                                "iteration": iteration,
                                "class": class_name,
                                "feature": support.feature,
                                "feature_position": support.feature_position,
                                "bin": bin_position,
                                "lower_raw_value": float(support.edges[bin_position]),
                                "upper_raw_value": float(support.edges[bin_position + 1]),
                                "n_cells": int(total_bin_counts[bin_position]),
                                "n_patients": int(
                                    np.count_nonzero(
                                        support.patient_bin_counts[:, bin_position]
                                    )
                                ),
                                "patient_equal_local_probability_change": float(
                                    bin_effect[bin_position, class_position]
                                ),
                                "centered_ale_probability": float(
                                    ale_curve[bin_position, class_position]
                                ),
                                "inside_q10_q90_contrast": bool(central[bin_position]),
                            }
                        )
                for class_position, class_name in enumerate(classes):
                    pair_rows.append(
                        {
                            "stage": stage.stage_key,
                            "lineage": stage.lineage,
                            "iteration": iteration,
                            "class": class_name,
                            "feature": support.feature,
                            "feature_position": support.feature_position,
                            "q10_raw_value": support.q10,
                            "q90_raw_value": support.q90,
                            "ale_q10_to_q90_probability_change": float(
                                response[class_position]
                            ),
                            "constant_or_flat_support": support.constant_or_flat_support,
                        }
                    )
            if iteration == 1 or iteration % 10 == 0 or iteration == config.iterations[-1]:
                logger.info(
                    "%s ALE pair %d/%d complete",
                    stage.lineage,
                    iteration,
                    len(config.iterations),
                )
            del scaler, xgb_model

        baseline_probability = baseline_sum_encoder / float(2 * len(config.iterations))
        baseline_prediction = np.asarray(manifest_classes, dtype=object)[
            baseline_probability.argmax(axis=1)
        ].astype(str)
        agreement = pd.DataFrame(
            {
                "stage": [stage.stage_key],
                "lineage": [stage.lineage],
                "eligible_dlbcl_cells": [n_cells],
                "patients": [len(patient_order)],
                "saved_prediction_column": [stage.saved_prediction_column],
                "saved_prediction_agreement": [
                    float(np.mean(baseline_prediction == saved_prediction))
                ],
            }
        )
        worker.clear_model_cache()
        pair_df = pd.DataFrame(pair_rows)
        curve_df = pd.DataFrame(curve_rows)

        summary_rows: list[dict[str, Any]] = []
        grouped_pairs = pair_df.groupby(
            ["stage", "lineage", "class", "feature", "feature_position"],
            sort=False,
            observed=True,
        )
        for keys, group in grouped_pairs:
            stage_key, lineage, class_name, feature, feature_position = keys
            responses = group["ale_q10_to_q90_probability_change"].to_numpy(dtype=float)
            mean_response = float(np.mean(responses))
            if mean_response > config.zero_tolerance:
                pair_consistency = float(np.mean(responses > config.zero_tolerance))
            elif mean_response < -config.zero_tolerance:
                pair_consistency = float(np.mean(responses < -config.zero_tolerance))
            else:
                pair_consistency = 0.0
            feature_curve = curve_df[
                (curve_df["class"] == class_name)
                & (curve_df["feature"] == feature)
                & curve_df["inside_q10_q90_contrast"]
            ]
            local_mean = (
                feature_curve.groupby("bin", sort=True)[
                    "patient_equal_local_probability_change"
                ]
                .mean()
                .to_numpy(dtype=float)
            )
            magnitude = float(np.sum(np.abs(local_mean)))
            if magnitude <= config.zero_tolerance or abs(mean_response) <= config.zero_tolerance:
                support_concordance = 0.0
            else:
                matching = (
                    local_mean > config.zero_tolerance
                    if mean_response > 0
                    else local_mean < -config.zero_tolerance
                )
                support_concordance = float(np.sum(np.abs(local_mean[matching])) / magnitude)
            symbol, label, consistency, alpha = _direction_symbol(
                mean_response,
                pair_consistency,
                support_concordance,
                config.consistency_threshold,
                config.zero_tolerance,
            )
            support = supports[int(feature_position)]
            summary_rows.append(
                {
                    "stage": stage_key,
                    "lineage": lineage,
                    "class": class_name,
                    "feature": feature,
                    "feature_position": int(feature_position),
                    "mean_ale_q10_to_q90_probability_change": mean_response,
                    "sd_ale_q10_to_q90_probability_change": float(
                        np.std(responses, ddof=1)
                    ),
                    "pair_sign_consistency": pair_consistency,
                    "support_sign_concordance": support_concordance,
                    "direction_consistency": consistency,
                    "direction_consistency_threshold": config.consistency_threshold,
                    "direction_symbol": symbol,
                    "direction_label": label,
                    "figure_alpha": alpha,
                    "q10_raw_value": support.q10,
                    "q90_raw_value": support.q90,
                    "n_iterations": len(responses),
                    "n_patients": len(patient_order),
                    "n_cells": n_cells,
                    "response_metric": "patient-equal first-order ALE q10-to-q90 contrast",
                    "response_is_causal": False,
                    "alpha_is_p_value": False,
                }
            )
        response_summary = pd.DataFrame(summary_rows)
        joined_summary, join_audit = _source_join(stage, response_summary)
        stage_report = {
            **stage_audit,
            "features": len(features),
            "classes": classes,
            "manifest_classes": list(map(str, manifest["classes"])),
            "quantile_bins_requested": config.quantile_bins,
            "execution_profile": asdict(profile),
            "memory_plan": plan,
            "response_rows": int(len(joined_summary)),
            "pair_response_rows": int(len(pair_df)),
            "curve_rows": int(len(curve_df)),
        }
        return (
            support_table,
            pair_df,
            curve_df,
            joined_summary,
            agreement,
            join_audit,
            stage_report,
        )
    finally:
        adata.file.close()
        del x_raw


def run(config: ResponseRunConfig, *, overwrite: bool = False) -> Path:
    """Execute flat-I/O ALE calculation and write `{output_prefix}__*` files."""
    if config.execution_profile not in PROFILES:
        raise ValueError(config.execution_profile)
    if config.quantile_bins != QUANTILE_BINS:
        raise ValueError(f"quantile_bins is locked to {QUANTILE_BINS}")
    if not math.isclose(config.consistency_threshold, CONSISTENCY_THRESHOLD):
        raise ValueError(f"consistency_threshold is locked to {CONSISTENCY_THRESHOLD}")
    if config.random_seed != 42:
        raise ValueError("random_seed is locked to 42")
    smoke = synthetic_exact_fast_smoke()
    if smoke["status"] != "pass":
        raise RuntimeError(f"Synthetic exact-fast grouping smoke failed: {smoke}")

    output_dirs = {stage.output_dir.resolve() for stage in config.stages}
    if len(output_dirs) != 1:
        raise ValueError("Every stage in one execution must share one output directory")
    out_dir = next(iter(output_dirs))
    prefix = config.output_prefix
    manifest_path = out_dir / f"{prefix}__ale_run.json"
    target_names = (
        f"{prefix}__ale_run.json",
        f"{prefix}__ale_bin_support.csv",
        f"{prefix}__paired_iteration_patient_bin_response.csv.gz",
        f"{prefix}__paired_iteration_class_feature_response.csv.gz",
        f"{prefix}__paired_iteration_ale_curve.csv.gz",
        f"{prefix}__class_feature_marker_response_summary.csv",
        f"{prefix}__source_importance_frequency_join_audit.csv",
        f"{prefix}__baseline_saved_annotation_agreement_audit.csv",
    )
    if not overwrite:
        existing = [name for name in target_names if (out_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"ALE output(s) already exist: {existing[0]}. Pass --overwrite to replace them."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(prefix)
    profile = PROFILES[config.execution_profile]

    manifest: dict[str, Any] = {
        "status": "running",
        "workflow": config.workflow,
        "output_prefix": prefix,
        "retraining": False,
        "source_models_read_only": True,
        "source_checkpoints_read_only": True,
        "source_attribution_tables_read_only": True,
        "execution_profile": asdict(profile),
        "synthetic_exact_fast_smoke": smoke,
        "direction_contract": {
            "metric": "patient-equal first-order ALE q10-to-q90 contrast",
            "symbol_positive": "higher marker value increases class probability",
            "symbol_negative": "higher marker value decreases class probability",
            "symbol_ambiguous": "flat, nonmonotonic, or below consistency threshold",
            "consistency": "minimum of pair sign consistency and support sign concordance",
            "alpha": "descriptive consistency mapping; not a p-value or confidence interval",
        },
    }
    write_json(manifest_path, manifest)

    worker = None
    current_phase = "verify_inputs"
    current_stage: str | None = None
    try:
        input_audits = []
        for stage in config.stages:
            current_stage = stage.stage_key
            input_audits.append(_verify_canonical_inputs(stage, iterations=config.iterations))
        current_stage = None
        input_audit = pd.concat(input_audits, ignore_index=True)

        current_phase = "worker_init"
        min_scratch_bytes = _estimate_ale_scratch_bytes(config.stages, profile)
        if torch.cuda.is_available() or not config.allow_cpu_fallback:
            worker = CudaMLPWorker(
                config.random_seed,
                min_free_bytes=min_scratch_bytes,
            )
        else:
            logger.warning("CUDA unavailable; running ALE MLP inference via CPU fallback")
            worker = _CpuMLPWorker(config.random_seed)
        manifest["cuda_worker"] = worker.info
        write_json(manifest_path, manifest)

        support_frames: list[pd.DataFrame] = []
        pair_frames: list[pd.DataFrame] = []
        curve_frames: list[pd.DataFrame] = []
        summary_frames: list[pd.DataFrame] = []
        agreement_frames: list[pd.DataFrame] = []
        join_frames: list[pd.DataFrame] = []
        stage_reports: list[dict[str, Any]] = []

        current_phase = "stage_inference"
        patient_path = out_dir / f"{prefix}__paired_iteration_patient_bin_response.csv.gz"
        patient_fields = [
            "stage",
            "lineage",
            "iteration",
            "patient",
            "class",
            "feature",
            "feature_position",
            "bin",
            "lower_raw_value",
            "upper_raw_value",
            "n_cells",
            "local_probability_change",
        ]
        with gzip.open(
            patient_path, "wt", encoding="utf-8", newline="", compresslevel=6
        ) as handle:
            patient_writer = csv.DictWriter(handle, fieldnames=patient_fields)
            patient_writer.writeheader()
            with ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="mlp_cuda_overlap"
            ) as overlap_pool:
                for stage in config.stages:
                    current_stage = stage.stage_key
                    (
                        support,
                        pair,
                        curve,
                        summary,
                        agreement,
                        join_audit,
                        stage_report,
                    ) = _stage_response(
                        stage,
                        config,
                        profile,
                        worker,
                        overlap_pool,
                        patient_writer,
                        logger,
                    )
                    support_frames.append(support)
                    pair_frames.append(pair)
                    curve_frames.append(curve)
                    summary_frames.append(summary)
                    agreement_frames.append(agreement)
                    join_frames.append(join_audit)
                    stage_reports.append(stage_report)
        current_stage = None

        current_phase = "write_outputs"
        outputs = {
            f"{prefix}__ale_bin_support.csv": pd.concat(support_frames, ignore_index=True),
            f"{prefix}__paired_iteration_class_feature_response.csv.gz": pd.concat(
                pair_frames, ignore_index=True
            ),
            f"{prefix}__paired_iteration_ale_curve.csv.gz": pd.concat(
                curve_frames, ignore_index=True
            ),
            f"{prefix}__class_feature_marker_response_summary.csv": pd.concat(
                summary_frames, ignore_index=True
            ),
            f"{prefix}__source_importance_frequency_join_audit.csv": pd.concat(
                join_frames, ignore_index=True
            ),
            f"{prefix}__baseline_saved_annotation_agreement_audit.csv": pd.concat(
                agreement_frames, ignore_index=True
            ),
        }
        written_files = [patient_path.name]
        for filename, frame in outputs.items():
            compression = GZIP_COMPRESSION if filename.endswith(".gz") else None
            frame.to_csv(out_dir / filename, index=False, compression=compression)
            written_files.append(filename)

        current_phase = "verify_unchanged"
        for row in input_audit.itertuples(index=False):
            stat = Path(row.resolved_path).stat()
            if int(stat.st_size) != int(row.size) or int(stat.st_mtime_ns) != int(row.mtime_ns):
                raise RuntimeError(f"Read-only input metadata changed during execution: {row.filename}")

        pfi_manifest_path = config.stages[0].pfi_dir / f"{config.stages[0].pfi_prefix}__pfi_run.json"
        pfi_manifest_stat = pfi_manifest_path.stat()
        pfi_manifest_sha = sha256_file(pfi_manifest_path)

        manifest.update(
            {
                "status": "complete",
                "input_unchanged": True,
                "source_models_read_only": True,
                "source_checkpoints_read_only": True,
                "source_attribution_tables_read_only": True,
                "source_pfi_manifest_filename": pfi_manifest_path.name,
                "source_pfi_manifest_size": int(pfi_manifest_stat.st_size),
                "source_pfi_manifest_sha256": pfi_manifest_sha,
                "stage_reports": stage_reports,
                "output_tables": sorted(written_files),
            }
        )
        write_json(manifest_path, manifest)
        return manifest_path
    except Exception as exc:
        logger.error("ALE run failed at phase=%s stage=%s: %s", current_phase, current_stage, exc)
        manifest.update(
            {
                "status": "failed",
                "input_unchanged": False,
                "error_type": type(exc).__name__,
                "failed_phase": current_phase,
                "failed_stage": current_stage,
            }
        )
        write_json(manifest_path, manifest)
        raise
    finally:
        if worker is not None:
            worker.close()


# ── Frozen XGB+MLP DLBCL Paired PFI Workflow ─────────────────────────────────
PFI_DEFAULT_REPEATS = 10
PFI_DEFAULT_TOP_K = 20
PFI_DEFAULT_MAX_STACKED_ROWS = 10_000_000
PFI_RECONCILIATION_TOLERANCE = 1e-10


class _CpuMLPWorker:
    """In-process CPU inference adapter used only when CUDA is unavailable."""

    def __init__(self, seed: int) -> None:
        self.device = torch.device("cpu")
        self.info: dict[str, Any] = {
            "status": "ready",
            "device": "cpu",
            "seed": int(seed),
            "fallback": True,
        }

    def predict(self, model_path: Path, x_scaled: np.ndarray, batch_size: int) -> np.ndarray:
        probs, _ = _predict_mlp(model_path, x_scaled, device=self.device, batch_size=batch_size)
        return np.ascontiguousarray(probs, dtype=np.float32)

    def clear_model_cache(self) -> int:
        return 0

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class PfiStageSpec:
    stage_key: str
    model_stage_key: str
    lineage: str
    checkpoint_path: Path
    model_dir: Path
    route_column: str | None
    route_value: str | None
    saved_prediction_column: str
    reference_label_column: str
    expected_classes: tuple[str, ...]
    exact_dlbcl_match: bool = False
    feature_count: int = FEATURE_COUNT


@dataclass(frozen=True)
class PfiRunConfig:
    workflow: str
    output_prefix: str
    stages: tuple[PfiStageSpec, ...]
    output_dir: Path
    permutation_repeats: int = PFI_DEFAULT_REPEATS
    random_seed: int = RANDOM_SEED
    top_k: int = PFI_DEFAULT_TOP_K
    max_stacked_rows: int = PFI_DEFAULT_MAX_STACKED_ROWS
    batch_size: int = INFERENCE_BATCH_SIZE
    execution_profile: str = "fast_chunk"
    iterations: tuple[int, ...] = ITERATIONS
    broad_column_names: bool = False
    require_exact_agreement: bool = False
    allow_cpu_fallback: bool = True


def _stable_text_code(value: str) -> int:
    return sum((position + 1) * ord(char) for position, char in enumerate(value))


def _patient_balanced_binary_loss(
    y_binary: np.ndarray,
    probability: np.ndarray,
    patients: np.ndarray,
) -> float:
    y_binary = np.asarray(y_binary, dtype=int)
    probability = np.clip(np.asarray(probability, dtype=float), 1e-7, 1.0 - 1e-7)
    patients = np.asarray(patients, dtype=str)
    if set(np.unique(y_binary)) != {0, 1}:
        return math.nan
    weights = np.zeros(len(y_binary), dtype=float)
    for label in (0, 1):
        label_mask = y_binary == label
        label_patients = sorted(pd.unique(patients[label_mask]))
        for patient in label_patients:
            local = label_mask & (patients == patient)
            weights[local] = 0.5 / len(label_patients) / int(local.sum())
    probabilities = np.column_stack([1.0 - probability, probability])
    return float(log_loss(y_binary, probabilities, labels=[0, 1], sample_weight=weights))


def _make_patient_permutation_stack(
    x_raw: np.ndarray,
    patients: np.ndarray,
    feature_indices: list[int],
    repeat: int,
    stage_position: int,
    random_seed: int,
) -> np.ndarray:
    """Permute one raw feature at a time within each DLBCL patient using exact deterministic seeds."""
    n_cells = x_raw.shape[0]
    stacked = np.tile(x_raw, (len(feature_indices), 1))
    patient_order = sorted(pd.unique(patients))
    for block_position, feature_idx in enumerate(feature_indices):
        block = stacked[block_position * n_cells : (block_position + 1) * n_cells]
        for patient in patient_order:
            local = np.flatnonzero(patients == patient)
            if len(local) < 2:
                continue
            seed = (
                random_seed
                + stage_position * 1_000_003
                + repeat * 10_007
                + feature_idx * 1_009
                + _stable_text_code(str(patient))
            )
            rng = np.random.default_rng(seed)
            block[local, feature_idx] = x_raw[rng.permutation(local), feature_idx]
    return np.ascontiguousarray(stacked, dtype=np.float32)


def _fixed_class_patient_groups(
    patients: np.ndarray,
    baseline_pred_idx: np.ndarray,
    classes: Sequence[str],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic groups for every non-empty patient x baseline class pair."""
    groups: list[dict[str, Any]] = []
    group_code = np.full(len(patients), -1, dtype=np.int32)
    for patient in sorted(pd.unique(patients)):
        patient_mask = patients == patient
        for class_idx, class_name in enumerate(classes):
            local = np.flatnonzero(patient_mask & (baseline_pred_idx == class_idx))
            if len(local) == 0:
                continue
            group_idx = len(groups)
            group_code[local] = group_idx
            groups.append(
                {
                    "patient": str(patient),
                    "class_idx": int(class_idx),
                    "class": str(class_name),
                    "n_cells": int(len(local)),
                }
            )
    if np.any(group_code < 0):
        raise RuntimeError("Every evaluated cell must belong to one fixed patient/class group")
    group_order = np.argsort(group_code, kind="stable")
    group_counts = np.bincount(group_code, minlength=len(groups)).astype(np.int64)
    group_starts = np.concatenate(
        [np.asarray([0], dtype=np.int64), np.cumsum(group_counts[:-1], dtype=np.int64)]
    )
    if [g["n_cells"] for g in groups] != group_counts.tolist():
        raise RuntimeError("Fixed patient/class group counts are inconsistent")
    return groups, group_order, group_starts, group_counts


def _paired_target_group_means(
    pair_probability_sum: np.ndarray,
    baseline_pred_idx: np.ndarray,
    group_order: np.ndarray,
    group_starts: np.ndarray,
    group_counts: np.ndarray,
    n_cells: int,
    n_classes: int,
) -> np.ndarray:
    """Reduce paired (XGB_i + MLP_i)/2 probabilities to fixed patient x baseline-class means."""
    pair_probability = (
        np.asarray(pair_probability_sum, dtype=np.float64) / 2.0
    ).reshape(-1, n_cells, n_classes)
    target_probability = np.take_along_axis(
        pair_probability,
        baseline_pred_idx[None, :, None],
        axis=2,
    )[:, :, 0]
    ordered = target_probability[:, group_order]
    group_sums = np.add.reduceat(ordered, group_starts, axis=1)
    return group_sums / group_counts[None, :]


def _pfi_pair_probability_sum(
    scaler: Any,
    xgb_model: xgb.XGBClassifier,
    mlp_path: Path,
    x_raw: np.ndarray,
    n_classes: int,
    worker: Any,
    batch_size: int,
    overlap_pool: ThreadPoolExecutor,
) -> np.ndarray:
    x_scaled = np.ascontiguousarray(scaler.transform(x_raw), dtype=np.float32)
    mlp_future = overlap_pool.submit(worker.predict, mlp_path, x_scaled, batch_size)
    xgb_prob = _align_probability_columns(
        xgb_model.predict_proba(x_scaled), getattr(xgb_model, "classes_", None), n_classes
    )
    mlp_prob = _align_probability_columns(mlp_future.result(), None, n_classes)
    return np.asarray(xgb_prob, dtype=np.float64) + np.asarray(mlp_prob, dtype=np.float64)


def _validate_pfi_stage_manifest(
    stage: PfiStageSpec,
    iterations: Sequence[int],
) -> dict[str, Any]:
    target_iterations = tuple(int(i) for i in iterations)
    manifest_path = stage_manifest_path(stage.model_dir, stage.model_stage_key)
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path.name)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"Incomplete frozen model package: {manifest_path.name}")
    if manifest.get("selected_combo") != "XGB+MLP":
        raise RuntimeError(f"Expected XGB+MLP package: {manifest_path.name}")
    if int(manifest.get("selected_iterations", -1)) != len(target_iterations):
        raise RuntimeError(
            f"Expected {len(target_iterations)} selected iterations: {manifest_path.name}"
        )
    available = set(map(int, manifest["available_iterations"]["XGB"]))
    available &= set(map(int, manifest["available_iterations"]["MLP"]))
    available &= set(map(int, manifest.get("scaler_iterations", [])))
    target_set = set(target_iterations)
    if tuple(sorted(v for v in available if v in target_set)) != target_iterations:
        raise RuntimeError(
            f"Incomplete scaler/XGB/MLP iteration set for {stage.model_stage_key}"
        )
    features = list(map(str, manifest.get("feature_names", [])))
    if len(features) != stage.feature_count or len(set(features)) != stage.feature_count:
        raise RuntimeError(
            f"Expected {stage.feature_count} unique features for {stage.stage_key}"
        )
    classes = list(map(str, manifest.get("classes", [])))
    if set(classes) != set(stage.expected_classes):
        raise RuntimeError(
            f"Class mismatch for {stage.stage_key}: manifest={classes}, expected={list(stage.expected_classes)}"
        )
    for iteration in target_iterations:
        for artifact in ("iteration.json", "scaler.joblib", "xgb_model.json", "mlp_model.pt"):
            ap = iteration_artifact_path(stage.model_dir, stage.model_stage_key, iteration, artifact)
            if not ap.is_file():
                raise FileNotFoundError(ap.name)
    return manifest


def _collect_pfi_read_only_inputs(
    stages: Sequence[PfiStageSpec],
    iterations: Sequence[int],
) -> tuple[pd.DataFrame, dict[str, Path]]:
    """Hash all read-only checkpoint and frozen-model inputs using basenames only."""
    by_name: dict[str, Path] = {}
    for stage in stages:
        candidates = [
            stage.checkpoint_path,
            stage_manifest_path(stage.model_dir, stage.model_stage_key),
        ]
        for iteration in iterations:
            for artifact in ("iteration.json", "scaler.joblib", "xgb_model.json", "mlp_model.pt"):
                candidates.append(
                    iteration_artifact_path(
                        stage.model_dir, stage.model_stage_key, iteration, artifact
                    )
                )
        for path in candidates:
            if not path.is_file():
                raise FileNotFoundError(path.name)
            resolved = path.resolve()
            prev = by_name.get(path.name)
            if prev is not None and prev != resolved:
                raise RuntimeError(f"Ambiguous duplicate basename in read-only inputs: {path.name}")
            by_name[path.name] = resolved

    rows: list[dict[str, Any]] = []
    for name in sorted(by_name):
        path = by_name[name]
        stat = path.stat()
        rows.append(
            {
                "path": name,
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
                "sha256": sha256_file(path),
            }
        )
    return pd.DataFrame(rows, columns=["path", "size", "mtime_ns", "sha256"]), by_name


def _assert_pfi_inputs_unchanged(
    audit_df: pd.DataFrame,
    resolved_map: dict[str, Path],
) -> None:
    for row in audit_df.itertuples(index=False):
        path = resolved_map[str(row.path)]
        stat = path.stat()
        if int(stat.st_size) != int(row.size) or int(stat.st_mtime_ns) != int(row.mtime_ns):
            raise RuntimeError(f"Read-only input metadata changed during PFI run: {row.path}")
        if sha256_file(path) != str(row.sha256):
            raise RuntimeError(f"Read-only input content changed during PFI run: {row.path}")


def _build_paired_patient_attribution(
    stage_key: str,
    lineage: str,
    features: Sequence[str],
    groups: Sequence[dict[str, Any]],
    iterations: Sequence[int],
    effect_sum: np.ndarray,
    effect_sumsq: np.ndarray,
    positive_count: np.ndarray,
    effect_count: np.ndarray,
) -> pd.DataFrame:
    if np.any(effect_count <= 0):
        raise RuntimeError(f"Missing paired attribution repeat values for {stage_key}")
    mean = effect_sum / effect_count
    variance_numerator = effect_sumsq - np.square(effect_sum) / effect_count
    variance = np.divide(
        np.maximum(variance_numerator, 0.0),
        np.maximum(effect_count - 1, 1),
        out=np.zeros_like(effect_sum),
        where=effect_count > 1,
    )
    sd = np.sqrt(variance)
    positive_fraction = positive_count / effect_count
    rows: list[dict[str, Any]] = []
    for iter_pos, iteration in enumerate(iterations):
        for feat_pos, feature in enumerate(features):
            for group_pos, group in enumerate(groups):
                rows.append(
                    {
                        "stage": stage_key,
                        "lineage": lineage,
                        "iteration": int(iteration),
                        "class": str(group["class"]),
                        "feature": str(feature),
                        "feature_position": int(feat_pos),
                        "patient": str(group["patient"]),
                        "mean_signed_probability_drop": float(mean[iter_pos, feat_pos, group_pos]),
                        "sd_signed_probability_drop_across_repeats": float(
                            sd[iter_pos, feat_pos, group_pos]
                        ),
                        "positive_repeat_fraction": float(
                            positive_fraction[iter_pos, feat_pos, group_pos]
                        ),
                        "permutation_repeats": int(effect_count[iter_pos, feat_pos, group_pos]),
                        "n_baseline_class_cells": int(group["n_cells"]),
                    }
                )
    return pd.DataFrame(rows)


def summarize_pfi_importance(
    long_df: pd.DataFrame,
    *,
    broad_column_names: bool = False,
) -> pd.DataFrame:
    """Summarize within-patient permutation effects into the canonical 24-column table."""
    keys = ["stage", "lineage", "class", "feature"]
    summary = (
        long_df.groupby(keys, as_index=False)
        .agg(
            signed_probability_drop_in_baseline_class=(
                "signed_probability_drop_in_baseline_class",
                "mean",
            ),
            probability_drop_sd=("signed_probability_drop_in_baseline_class", "std"),
            positive_effect_fraction=(
                "signed_probability_drop_in_baseline_class",
                lambda values: float(np.mean(np.asarray(values, dtype=float) > 0)),
            ),
            mean_label_flip_rate_in_baseline_class=(
                "baseline_class_label_flip_rate",
                "mean",
            ),
            signed_delta_self_target_ovr_log_loss=(
                "signed_delta_self_target_ovr_log_loss",
                "mean",
            ),
            n_total_lineage_cells=("n_total_lineage_cells", "max"),
            n_patients=("patient", "nunique"),
            repeats=("repeat", "nunique"),
        )
    )
    patient_counts = (
        long_df.groupby(keys + ["patient"], as_index=False)["n_baseline_class_cells"]
        .max()
        .groupby(keys, as_index=False)["n_baseline_class_cells"]
        .sum()
    )
    summary = summary.merge(patient_counts, on=keys, how="left", validate="one_to_one")
    summary["primary_importance_metric"] = "signed_probability_drop_in_baseline_class"
    summary["positive_delta"] = summary[
        "signed_probability_drop_in_baseline_class"
    ].clip(lower=0.0)
    totals = summary.groupby(["stage", "class"])["positive_delta"].transform("sum")
    summary["class_normalized_importance"] = np.where(
        totals > 0, summary["positive_delta"] / totals, 0.0
    )
    summary["class_normalized_importance_percent"] = 100.0 * summary[
        "class_normalized_importance"
    ]
    other_means = []
    for _, row in summary.iterrows():
        peers = summary.loc[
            summary["stage"].eq(row["stage"])
            & summary["feature"].eq(row["feature"])
            & ~summary["class"].eq(row["class"]),
            "class_normalized_importance",
        ]
        other_means.append(float(peers.mean()) if len(peers) else math.nan)
    summary["other_subtype_mean_importance"] = other_means
    summary["other_subtype_mean_importance_percent"] = (
        100.0 * summary["other_subtype_mean_importance"]
    )
    summary["subtype_specificity_excess"] = (
        summary["class_normalized_importance"] - summary["other_subtype_mean_importance"]
    )
    summary["subtype_specificity_excess_percent_points"] = (
        100.0 * summary["subtype_specificity_excess"]
    )
    epsilon = 1e-12
    summary["subtype_specificity_ratio"] = (
        summary["class_normalized_importance"] + epsilon
    ) / (summary["other_subtype_mean_importance"] + epsilon)
    summary["distinctive_positive"] = (
        summary["signed_probability_drop_in_baseline_class"].gt(0)
        & summary["subtype_specificity_excess"].gt(0)
    )
    summary["rank_within_class"] = (
        summary.groupby(["stage", "class"])["subtype_specificity_excess"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    summary = summary.sort_values(
        ["stage", "class", "rank_within_class", "feature"]
    ).reset_index(drop=True)
    if broad_column_names:
        summary = summary.rename(
            columns={
                "other_subtype_mean_importance": "other_class_mean_importance",
                "other_subtype_mean_importance_percent": "other_class_mean_importance_percent",
                "subtype_specificity_excess": "class_specificity_excess",
                "subtype_specificity_excess_percent_points": (
                    "class_specificity_excess_percent_points"
                ),
                "subtype_specificity_ratio": "class_specificity_ratio",
            }
        )
    return summary


def summarize_pfi_paired_attribution(
    patient_df: pd.DataFrame,
    top_k: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank positive class support within every paired frozen iteration (21-column frequency)."""
    class_keys = [
        "stage",
        "lineage",
        "iteration",
        "class",
        "feature",
        "feature_position",
    ]
    class_df = (
        patient_df.groupby(class_keys, as_index=False)
        .agg(
            mean_signed_probability_drop=("mean_signed_probability_drop", "mean"),
            sd_signed_probability_drop_across_patients=(
                "mean_signed_probability_drop",
                "std",
            ),
            positive_patient_fraction=(
                "mean_signed_probability_drop",
                lambda values: float(np.mean(np.asarray(values, dtype=float) > 0)),
            ),
            mean_positive_repeat_fraction=("positive_repeat_fraction", "mean"),
            n_patients=("patient", "nunique"),
            n_baseline_class_cells=("n_baseline_class_cells", "sum"),
        )
    )
    ranked_frames: list[pd.DataFrame] = []
    for _, local in class_df.groupby(
        ["stage", "lineage", "iteration", "class"], sort=False
    ):
        ranked = local.sort_values(
            ["mean_signed_probability_drop", "feature_position"],
            ascending=[False, True],
            kind="mergesort",
        ).copy()
        ranked["signed_rank_within_class_iteration"] = np.arange(1, len(ranked) + 1)
        ranked["positive_attribution"] = ranked["mean_signed_probability_drop"].gt(0.0)
        ranked["signed_top_k"] = ranked["signed_rank_within_class_iteration"].le(top_k)
        ranked["positive_top_k_attribution"] = (
            ranked["positive_attribution"] & ranked["signed_top_k"]
        )
        ranked_frames.append(ranked)
    ranked_df = pd.concat(ranked_frames, ignore_index=True).sort_values(
        ["stage", "class", "iteration", "signed_rank_within_class_iteration"]
    )

    frequency_keys = ["stage", "lineage", "class", "feature", "feature_position"]
    frequency_df = (
        ranked_df.groupby(frequency_keys, as_index=False)
        .agg(
            positive_top_k_count=("positive_top_k_attribution", "sum"),
            signed_top_k_count=("signed_top_k", "sum"),
            mean_iteration_signed_probability_drop=(
                "mean_signed_probability_drop",
                "mean",
            ),
            sd_iteration_signed_probability_drop=(
                "mean_signed_probability_drop",
                "std",
            ),
            positive_iteration_fraction=("positive_attribution", "mean"),
            mean_signed_rank=("signed_rank_within_class_iteration", "mean"),
            median_signed_rank=("signed_rank_within_class_iteration", "median"),
            n_iterations=("iteration", "nunique"),
        )
    )
    frequency_df["positive_top_k_attribution_frequency"] = (
        frequency_df["positive_top_k_count"] / frequency_df["n_iterations"]
    )
    frequency_df["positive_top_k_attribution_frequency_percent"] = (
        100.0 * frequency_df["positive_top_k_attribution_frequency"]
    )
    frequency_df["signed_top_k_frequency_audit"] = (
        frequency_df["signed_top_k_count"] / frequency_df["n_iterations"]
    )
    frequency_df["top_k"] = int(top_k)
    frequency_df["ranking_metric"] = "mean_signed_probability_drop"
    frequency_df["ranking_scope"] = "within paired iteration and final ensemble class"
    frequency_df["positive_gate"] = "mean_signed_probability_drop > 0"
    frequency_df["tie_break"] = "frozen manifest feature order"
    frequency_df = frequency_df.sort_values(
        [
            "stage",
            "class",
            "positive_top_k_attribution_frequency",
            "mean_iteration_signed_probability_drop",
            "feature_position",
        ],
        ascending=[True, True, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return ranked_df.reset_index(drop=True), frequency_df


def reconcile_pfi_paired_and_ensemble(
    paired_class_df: pd.DataFrame,
    ensemble_summary: pd.DataFrame,
    tolerance: float = PFI_RECONCILIATION_TOLERANCE,
) -> pd.DataFrame:
    """Verify paired-iteration mean attribution reproduces ensemble attribution."""
    keys = ["stage", "lineage", "class", "feature"]
    paired_mean = (
        paired_class_df.groupby(keys, as_index=False)["mean_signed_probability_drop"]
        .mean()
        .rename(
            columns={
                "mean_signed_probability_drop": (
                    "paired_iteration_mean_signed_probability_drop"
                )
            }
        )
    )
    ensemble = ensemble_summary[
        keys + ["signed_probability_drop_in_baseline_class"]
    ].rename(
        columns={
            "signed_probability_drop_in_baseline_class": (
                "ensemble_signed_probability_drop"
            )
        }
    )
    audit = paired_mean.merge(ensemble, on=keys, how="outer", validate="one_to_one")
    audit["signed_difference"] = (
        audit["paired_iteration_mean_signed_probability_drop"]
        - audit["ensemble_signed_probability_drop"]
    )
    audit["absolute_difference"] = audit["signed_difference"].abs()
    audit["tolerance"] = float(tolerance)
    audit["within_tolerance"] = audit["absolute_difference"].le(tolerance)
    return audit.sort_values(keys).reset_index(drop=True)


def _evaluate_pfi_stage(
    adata: ad.AnnData,
    stage: PfiStageSpec,
    manifest: dict[str, Any],
    config: PfiRunConfig,
    worker: Any,
    logger: logging.Logger,
    stage_position: int,
    overlap_pool: ThreadPoolExecutor,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    classes = list(map(str, manifest["classes"]))
    features = list(map(str, manifest["feature_names"]))
    obs = adata.obs
    if stage.exact_dlbcl_match:
        mask = obs["Disease"].astype("string").str.strip().eq("DLBCL")
    else:
        mask = obs["Disease"].astype("string").str.contains("DLBCL", na=False)
    if stage.route_column is not None:
        mask = mask & obs[stage.route_column].astype("string").eq(str(stage.route_value))
    selected_idx = np.flatnonzero(mask.to_numpy(dtype=bool))
    if len(selected_idx) == 0:
        raise RuntimeError(f"No eligible DLBCL cells found for PFI stage {stage.stage_key}")
    patients = obs.iloc[selected_idx]["PatientID"].astype("string").to_numpy(dtype=str)
    saved_prediction = (
        obs.iloc[selected_idx][stage.saved_prediction_column].astype("string").to_numpy(dtype=str)
    )

    var_names = list(map(str, adata.var_names))
    missing_features = [f for f in features if f not in var_names]
    if missing_features:
        raise KeyError(f"Missing checkpoint features for {stage.stage_key}: {missing_features}")
    feature_idx = np.asarray([var_names.index(f) for f in features], dtype=int)
    x_raw = read_backed_rows(adata, selected_idx, feature_idx)
    n_cells, n_features = x_raw.shape
    n_classes = len(classes)
    iterations = tuple(int(i) for i in config.iterations)
    component_count = 2 * len(iterations)

    logger.info(
        "%s PFI: %d cells, %d patients, %d classes, %d features, %d iterations",
        stage.lineage,
        n_cells,
        pd.Series(patients).nunique(),
        n_classes,
        n_features,
        len(iterations),
    )

    iteration_pairs: list[tuple[int, Any, xgb.XGBClassifier, Path]] = []
    for iteration in iterations:
        scaler = joblib.load(
            iteration_artifact_path(stage.model_dir, stage.model_stage_key, iteration, "scaler.joblib")
        )
        xgb_model = xgb.XGBClassifier(device="cpu")
        xgb_model.load_model(
            str(
                iteration_artifact_path(
                    stage.model_dir, stage.model_stage_key, iteration, "xgb_model.json"
                )
            )
        )
        xgb_model.get_booster().set_param({"device": "cpu"})
        mlp_path = iteration_artifact_path(
            stage.model_dir, stage.model_stage_key, iteration, "mlp_model.pt"
        )
        iteration_pairs.append((iteration, scaler, xgb_model, mlp_path))

    baseline_sum = np.zeros((n_cells, n_classes), dtype=np.float64)
    for pos, (_, scaler, xgb_model, mlp_path) in enumerate(iteration_pairs, start=1):
        baseline_sum += _pfi_pair_probability_sum(
            scaler,
            xgb_model,
            mlp_path,
            x_raw,
            n_classes,
            worker,
            config.batch_size,
            overlap_pool,
        )
        if pos == 1 or pos % 10 == 0 or pos == len(iteration_pairs):
            logger.info("%s PFI baseline %d/%d", stage.lineage, pos, len(iteration_pairs))

    baseline_prob = baseline_sum / float(component_count)
    baseline_pred_idx = baseline_prob.argmax(axis=1)
    baseline_pred = np.asarray(classes, dtype=object)[baseline_pred_idx].astype(str)
    agreement = float(np.mean(baseline_pred == saved_prediction))

    paired_groups, group_order, group_starts, group_counts = _fixed_class_patient_groups(
        patients, baseline_pred_idx, classes
    )
    n_groups = len(paired_groups)
    baseline_pair_group_means = np.zeros((len(iterations), n_groups), dtype=np.float64)
    for pos, (_, scaler, xgb_model, mlp_path) in enumerate(iteration_pairs, start=1):
        pair_sum = _pfi_pair_probability_sum(
            scaler,
            xgb_model,
            mlp_path,
            x_raw,
            n_classes,
            worker,
            config.batch_size,
            overlap_pool,
        )
        baseline_pair_group_means[pos - 1] = _paired_target_group_means(
            pair_sum,
            baseline_pred_idx,
            group_order,
            group_starts,
            group_counts,
            n_cells,
            n_classes,
        )[0]

    acc_shape = (len(iterations), n_features, n_groups)
    paired_effect_sum = np.zeros(acc_shape, dtype=np.float64)
    paired_effect_sumsq = np.zeros(acc_shape, dtype=np.float64)
    paired_positive_count = np.zeros(acc_shape, dtype=np.int32)
    paired_effect_count = np.zeros(acc_shape, dtype=np.int32)

    long_rows: list[dict[str, Any]] = []
    features_per_chunk = max(1, min(n_features, config.max_stacked_rows // n_cells))
    patient_order = sorted(pd.unique(patients))
    for repeat in range(config.permutation_repeats):
        logger.info("%s PFI repeat %d/%d", stage.lineage, repeat + 1, config.permutation_repeats)
        for chunk_start in range(0, n_features, features_per_chunk):
            feature_positions = list(
                range(chunk_start, min(chunk_start + features_per_chunk, n_features))
            )
            permutation_stack = _make_patient_permutation_stack(
                x_raw,
                patients,
                feature_positions,
                repeat,
                stage_position,
                config.random_seed,
            )
            feature_array = np.asarray(feature_positions, dtype=np.int64)
            perturbed_sum = np.zeros(
                (len(feature_positions) * n_cells, n_classes), dtype=np.float64
            )
            for pos, (_, scaler, xgb_model, mlp_path) in enumerate(iteration_pairs, start=1):
                pair_sum = _pfi_pair_probability_sum(
                    scaler,
                    xgb_model,
                    mlp_path,
                    permutation_stack,
                    n_classes,
                    worker,
                    config.batch_size,
                    overlap_pool,
                )
                perturbed_sum += pair_sum
                perturbed_group_means = _paired_target_group_means(
                    pair_sum,
                    baseline_pred_idx,
                    group_order,
                    group_starts,
                    group_counts,
                    n_cells,
                    n_classes,
                )
                paired_effect = (
                    baseline_pair_group_means[pos - 1][None, :] - perturbed_group_means
                )
                paired_effect_sum[pos - 1, feature_array, :] += paired_effect
                paired_effect_sumsq[pos - 1, feature_array, :] += np.square(paired_effect)
                paired_positive_count[pos - 1, feature_array, :] += (
                    paired_effect > 0
                ).astype(np.int32)
                paired_effect_count[pos - 1, feature_array, :] += 1

            perturbed_prob = (perturbed_sum / float(component_count)).reshape(
                len(feature_positions), n_cells, n_classes
            )
            for local_pos, feat_pos in enumerate(feature_positions):
                feature = features[feat_pos]
                feature_prob = perturbed_prob[local_pos]
                feature_pred_idx = feature_prob.argmax(axis=1)
                for class_idx, class_name in enumerate(classes):
                    for patient in patient_order:
                        patient_mask = patients == patient
                        baseline_class_mask = patient_mask & (baseline_pred_idx == class_idx)
                        n_baseline_class = int(baseline_class_mask.sum())
                        if n_baseline_class == 0:
                            continue
                        probability_drop = float(
                            (
                                baseline_prob[baseline_class_mask, class_idx]
                                - feature_prob[baseline_class_mask, class_idx]
                            ).mean()
                        )
                        flip_rate = float(
                            (feature_pred_idx[baseline_class_mask] != class_idx).mean()
                        )
                        patient_indices = np.flatnonzero(patient_mask)
                        self_target = baseline_pred_idx[patient_indices] == class_idx
                        baseline_loss = _patient_balanced_binary_loss(
                            self_target,
                            baseline_prob[patient_indices, class_idx],
                            np.asarray([patient] * len(patient_indices), dtype=str),
                        )
                        permuted_loss = _patient_balanced_binary_loss(
                            self_target,
                            feature_prob[patient_indices, class_idx],
                            np.asarray([patient] * len(patient_indices), dtype=str),
                        )
                        delta_loss = (
                            permuted_loss - baseline_loss
                            if np.isfinite(permuted_loss) and np.isfinite(baseline_loss)
                            else math.nan
                        )
                        long_rows.append(
                            {
                                "stage": stage.stage_key,
                                "lineage": stage.lineage,
                                "class": class_name,
                                "feature": feature,
                                "patient": str(patient),
                                "repeat": repeat + 1,
                                "seed": int(
                                    config.random_seed
                                    + stage_position * 1_000_003
                                    + repeat * 10_007
                                    + feat_pos * 1_009
                                    + _stable_text_code(str(patient))
                                ),
                                "signed_probability_drop_in_baseline_class": probability_drop,
                                "baseline_class_label_flip_rate": flip_rate,
                                "baseline_self_target_ovr_log_loss": baseline_loss,
                                "permuted_self_target_ovr_log_loss": permuted_loss,
                                "signed_delta_self_target_ovr_log_loss": delta_loss,
                                "n_baseline_class_cells": n_baseline_class,
                                "n_patient_lineage_cells": int(patient_mask.sum()),
                                "n_total_lineage_cells": int(n_cells),
                                "component_count": int(component_count),
                            }
                        )

    paired_patient_df = _build_paired_patient_attribution(
        stage.stage_key,
        stage.lineage,
        features,
        paired_groups,
        iterations,
        paired_effect_sum,
        paired_effect_sumsq,
        paired_positive_count,
        paired_effect_count,
    )
    worker.clear_model_cache()
    return pd.DataFrame(long_rows), paired_patient_df, agreement


def run_pfi(config: PfiRunConfig, *, overwrite: bool = False) -> Path:
    """Execute self-contained frozen XGB+MLP paired PFI and write flat `{prefix}__*` files."""
    if config.permutation_repeats < 1:
        raise ValueError(f"permutation_repeats must be >= 1, got {config.permutation_repeats}")
    if config.top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {config.top_k}")
    if not config.stages:
        raise ValueError("PfiRunConfig requires at least one stage")

    out_dir = Path(config.output_dir)
    prefix = config.output_prefix
    target_names = (
        f"{prefix}__pfi_run.json",
        f"{prefix}__selected_read_only_input_audit.csv",
        f"{prefix}__class_feature_joint_importance_summary.csv",
        f"{prefix}__paired_iteration_top20_attribution_frequency.csv",
        f"{prefix}__paired_iteration_vs_ensemble_reconciliation.csv",
    )
    if not overwrite:
        existing = [name for name in target_names if (out_dir / name).exists()]
        if existing:
            raise FileExistsError(
                f"PFI output(s) already exist: {existing[0]}. Pass --overwrite to replace them."
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(f"{prefix}_pfi")
    manifest_path = out_dir / f"{prefix}__pfi_run.json"
    iterations_list = [int(i) for i in config.iterations]
    run_id = f"{prefix}_pfi_seed{config.random_seed}"

    run_manifest: dict[str, Any] = {
        "status": "running",
        "run_id": run_id,
        "workflow": config.workflow,
        "output_prefix": prefix,
        "execution_profile": config.execution_profile,
        "retraining": False,
        "source_models_read_only": True,
        "source_h5ad_read_only": True,
        "selected_models": list(MODEL_KEYS),
        "selected_iterations": iterations_list,
        "ensemble_component_count": 2 * len(iterations_list),
        "permutation_repeats": int(config.permutation_repeats),
        "random_seed": int(config.random_seed),
        "top_k": int(config.top_k),
        "max_stacked_rows": int(config.max_stacked_rows),
        "batch_size": int(config.batch_size),
        "paired_iteration_attribution": {
            "enabled": True,
            "top_k": int(config.top_k),
            "pairing": "iteration-matched (XGB_i + MLP_i) / 2",
            "patient_weighting": "repeat mean within patient, then equal patient mean",
            "ranking_metric": "mean signed probability drop within paired iteration and class",
            "positive_gate": "mean signed probability drop > 0; negative features never fill top-k",
            "tie_break": "frozen manifest feature order",
            "not_training_feature_selection": True,
        },
    }
    write_json(manifest_path, run_manifest)

    worker: Any = None
    open_adatas: dict[Path, ad.AnnData] = {}
    current_phase = "verify_inputs"
    current_stage: str | None = None
    try:
        stage_manifests = {}
        for stage in config.stages:
            current_stage = stage.stage_key
            stage_manifests[stage.stage_key] = _validate_pfi_stage_manifest(stage, iterations_list)
        current_stage = None
        input_audit, resolved_map = _collect_pfi_read_only_inputs(config.stages, iterations_list)
        input_audit.to_csv(
            out_dir / f"{prefix}__selected_read_only_input_audit.csv",
            index=False,
        )

        current_phase = "worker_init"
        min_scratch_bytes = _estimate_pfi_scratch_bytes(config)
        if torch.cuda.is_available():
            worker = CudaMLPWorker(config.random_seed, min_free_bytes=min_scratch_bytes)
        elif config.allow_cpu_fallback:
            logger.warning("CUDA unavailable; running PFI MLP inference via CPU fallback")
            worker = _CpuMLPWorker(config.random_seed)
        else:
            raise RuntimeError("CUDA is not available for PFI MLP inference")
        run_manifest["cuda_worker"] = worker.info
        write_json(manifest_path, run_manifest)

        current_phase = "stage_inference"
        long_frames: list[pd.DataFrame] = []
        paired_patient_frames: list[pd.DataFrame] = []
        stage_agreements: dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pfi_mlp_overlap") as pool:
            for stage_position, stage in enumerate(config.stages, start=1):
                current_stage = stage.stage_key
                ckpt_resolved = stage.checkpoint_path.resolve()
                if ckpt_resolved not in open_adatas:
                    open_adatas[ckpt_resolved] = ad.read_h5ad(ckpt_resolved, backed="r")
                adata = open_adatas[ckpt_resolved]
                required_obs = {
                    "Disease",
                    "PatientID",
                    stage.saved_prediction_column,
                    stage.reference_label_column,
                }
                if stage.route_column is not None:
                    required_obs.add(stage.route_column)
                missing_obs = sorted(required_obs - set(adata.obs.columns))
                if missing_obs:
                    raise KeyError(
                        f"Checkpoint {stage.checkpoint_path.name} lacks required obs columns: {missing_obs}"
                    )
                long_df, paired_patient_df, agreement = _evaluate_pfi_stage(
                    adata,
                    stage,
                    stage_manifests[stage.stage_key],
                    config,
                    worker,
                    logger,
                    stage_position,
                    pool,
                )
                stage_agreements[stage.stage_key] = agreement
                if config.require_exact_agreement and agreement != 1.0:
                    raise RuntimeError(
                        f"Reconstructed ensemble for {stage.stage_key} did not match "
                        f"{stage.saved_prediction_column}: agreement={agreement:.6f}"
                    )
                long_frames.append(long_df)
                paired_patient_frames.append(paired_patient_df)
        current_stage = None

        current_phase = "summarize_and_write"
        importance_long = pd.concat(long_frames, ignore_index=True)
        importance_summary = summarize_pfi_importance(
            importance_long,
            broad_column_names=config.broad_column_names,
        )
        paired_patient_all = pd.concat(paired_patient_frames, ignore_index=True)
        paired_class_df, paired_frequency_df = summarize_pfi_paired_attribution(
            paired_patient_all,
            config.top_k,
        )
        reconciliation = reconcile_pfi_paired_and_ensemble(
            paired_class_df,
            importance_summary,
            tolerance=PFI_RECONCILIATION_TOLERANCE,
        )
        if not bool(reconciliation["within_tolerance"].all()):
            max_diff = float(reconciliation["absolute_difference"].max())
            raise RuntimeError(
                f"Paired PFI attribution does not reconcile with ensemble importance "
                f"(max_abs_diff={max_diff:.3e} > {PFI_RECONCILIATION_TOLERANCE:.1e})"
            )

        importance_summary.to_csv(
            out_dir / f"{prefix}__class_feature_joint_importance_summary.csv",
            index=False,
        )
        paired_frequency_df.to_csv(
            out_dir / f"{prefix}__paired_iteration_top20_attribution_frequency.csv",
            index=False,
        )
        reconciliation.to_csv(
            out_dir / f"{prefix}__paired_iteration_vs_ensemble_reconciliation.csv",
            index=False,
        )

        worker.close()
        worker = None
        for handle in open_adatas.values():
            handle.file.close()
        open_adatas.clear()

        current_phase = "verify_unchanged"
        _assert_pfi_inputs_unchanged(input_audit, resolved_map)

        pfi_csv_names = (
            f"{prefix}__selected_read_only_input_audit.csv",
            f"{prefix}__class_feature_joint_importance_summary.csv",
            f"{prefix}__paired_iteration_top20_attribution_frequency.csv",
            f"{prefix}__paired_iteration_vs_ensemble_reconciliation.csv",
        )
        output_file_hashes = {
            name: {
                "size": int((out_dir / name).stat().st_size),
                "sha256": sha256_file(out_dir / name),
            }
            for name in pfi_csv_names
        }

        n_classes_total = int(
            importance_summary[["stage", "class"]].drop_duplicates().shape[0]
        )
        n_features_total = int(importance_summary["feature"].nunique())
        run_manifest.update(
            {
                "status": "complete",
                "completed_at": datetime.now().astimezone().isoformat(),
                "input_unchanged": True,
                "source_models_read_only": True,
                "source_h5ad_read_only": True,
                "feature_count": n_features_total,
                "class_count": n_classes_total,
                "subtype_count": n_classes_total,
                "baseline_saved_prediction_agreement": (
                    float(next(iter(stage_agreements.values())))
                    if len(stage_agreements) == 1
                    else float(min(stage_agreements.values()))
                ),
                "stage_baseline_saved_prediction_agreement": stage_agreements,
                "paired_iteration_reconciliation_max_absolute_difference": float(
                    reconciliation["absolute_difference"].max()
                ),
                "output_file_hashes": output_file_hashes,
                "output_tables": sorted(target_names),
            }
        )
        write_json(manifest_path, run_manifest)
        return manifest_path
    except Exception as exc:
        logger.error("PFI run failed at phase=%s stage=%s: %s", current_phase, current_stage, exc)
        run_manifest.update(
            {
                "status": "failed",
                "input_unchanged": False,
                "error_type": type(exc).__name__,
                "failed_phase": current_phase,
                "failed_stage": current_stage,
            }
        )
        write_json(manifest_path, run_manifest)
        raise
    finally:
        if worker is not None:
            worker.close()
        for handle in open_adatas.values():
            handle.file.close()
