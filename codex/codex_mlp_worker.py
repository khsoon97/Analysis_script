#!/usr/bin/env python3
"""CODEX MLP Worker: Isolated PyTorch SimpleMLP training and persistent CUDA inference.

Inputs:
  - Training mode: temporary .npz archive containing X_train, y_train, and X_test.
  - CUDA-worker mode: JSONL requests on stdin referencing .npy inputs inside --exchange-root.

Outputs:
  - Training mode: predicted softmax probabilities (.npy) and optional frozen checkpoint (.pt).
  - CUDA-worker mode: predicted softmax probabilities (.npy) and JSONL status responses on stdout.

Usage:
  python codex/codex_mlp_worker.py --mode train <in.npz> <out.npy> <n_classes> [model_out.pt] [random_seed]
  python codex/codex_mlp_worker.py --mode cuda-worker --exchange-root <dir> [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── Model Definition ─────────────────────────────────────────────────────────
MODEL_CACHE_SIZE = 100


class SimpleMLP(nn.Module):
    """Two-hidden-layer MLP classifier.

    Architecture:
        Input(D) -> Linear(256) -> BatchNorm1d -> ReLU -> Dropout(0.5)
                 -> Linear(128) -> BatchNorm1d -> ReLU -> Dropout(0.5)
                 -> Linear(n_classes)
    """

    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: Sequence[int] | None = None,
        dropout_rate: float = 0.5,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dims[1], n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_train_mode(
    in_file: str,
    out_file: str,
    n_classes: int,
    model_out: str | None = None,
    random_seed: int = 42,
) -> int:
    """Train SimpleMLP for 30 epochs and save predicted softmax probabilities."""
    if model_out in (None, "", "__NONE__"):
        model_out = None

    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        data = np.load(in_file)
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_test = data["X_test"]
    except Exception as exc:
        print(f"[MLP] Failed to load input data: {exc}", file=sys.stderr)
        return 1

    input_dim = X_train.shape[1]

    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.long)

    # Preserve the 7:3 structure of the outer GroupShuffleSplit:
    # no separate internal validation split or early stopping inside the MLP.
    train_dataset = TensorDataset(X_tr_t, y_tr_t)

    batch_size = min(4096, len(train_dataset))
    if len(train_dataset) > 1 and len(train_dataset) % batch_size == 1:
        batch_size -= 1
    if batch_size < 2:
        raise ValueError(
            f"BatchNorm MLP training requires at least 2 cells: n={len(train_dataset)}"
        )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(random_seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=loader_generator,
    )

    model = SimpleMLP(input_dim, n_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()

    max_epochs = 30

    model.train()
    for _ in range(max_epochs):
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        train_loss /= len(train_dataset)

    model.eval()
    X_te_t = torch.tensor(X_test, dtype=torch.float32)
    test_dataset = TensorDataset(X_te_t)
    test_loader = DataLoader(test_dataset, batch_size=8192, shuffle=False)

    all_probs = []
    with torch.no_grad():
        for (bx,) in test_loader:
            bx = bx.to(device)
            logits = model(bx)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)

    pred_probs_full = np.concatenate(all_probs, axis=0)

    try:
        np.save(out_file, pred_probs_full)
    except Exception as exc:
        print(f"[MLP] Failed to save results: {exc}", file=sys.stderr)
        return 1

    if model_out is not None:
        model_out_path = Path(model_out)
        tmp_path = model_out_path.with_suffix(model_out_path.suffix + ".tmp")
        try:
            model_out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "format_version": "1.0",
                    "pipeline_version": "1.0",
                    "model_type": "SimpleMLP",
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "input_dim": int(input_dim),
                    "n_classes": int(n_classes),
                    "hidden_dims": [256, 128],
                    "dropout_rate": 0.5,
                    "max_epochs": int(max_epochs),
                    "train_batch_size": int(batch_size),
                    "random_seed": int(random_seed),
                    "torch_version": torch.__version__,
                },
                tmp_path,
            )
            os.replace(tmp_path, model_out_path)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            print(f"[MLP] Failed to save model package: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    del data, X_train, y_train, X_test
    del model, optimizer, criterion, train_loader, test_loader
    del X_tr_t, y_tr_t, X_te_t, all_probs, pred_probs_full

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return 0


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def configure_cuda(seed: int) -> torch.device:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available inside the isolated MLP worker")
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")

    left = torch.linspace(-1.0, 1.0, 64 * 64, device=device).reshape(64, 64)
    right = torch.linspace(1.0, -1.0, 64 * 64, device=device).reshape(64, 64)
    probe = left @ right
    torch.cuda.synchronize(device)
    if not bool(torch.isfinite(probe).all().item()):
        raise RuntimeError("CUDA cuBLAS preflight returned non-finite values")
    del left, right, probe
    torch.cuda.empty_cache()
    return device


def load_torch_package(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def path_under_root(value: str, root: Path) -> Path:
    path = Path(value).resolve()
    path.relative_to(root)
    return path


class FrozenMLPRunner:
    """LRU-cached CUDA inference runner for frozen SimpleMLP packages."""

    def __init__(self, device: torch.device, exchange_root: Path) -> None:
        self.device = device
        self.exchange_root = exchange_root.resolve()
        self.model_path: Path | None = None
        self.model: SimpleMLP | None = None
        self.input_dim: int | None = None
        self.n_classes: int | None = None
        self.model_cache: OrderedDict[
            Path, tuple[SimpleMLP, int, int]
        ] = OrderedDict()

    def load_model(self, model_path: Path) -> bool:
        resolved = model_path.resolve()
        cached = self.model_cache.get(resolved)
        if cached is not None:
            self.model_cache.move_to_end(resolved)
            self.model, self.input_dim, self.n_classes = cached
            self.model_path = resolved
            return True
        package = load_torch_package(resolved)
        input_dim = int(package["input_dim"])
        n_classes = int(package["n_classes"])
        model = SimpleMLP(
            input_dim=input_dim,
            n_classes=n_classes,
            hidden_dims=package.get("hidden_dims", [256, 128]),
            dropout_rate=float(package.get("dropout_rate", 0.5)),
        ).to(self.device)
        model.load_state_dict(package["state_dict"])
        model.eval()
        self.model = model
        self.model_path = resolved
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.model_cache[resolved] = (model, input_dim, n_classes)
        if len(self.model_cache) > MODEL_CACHE_SIZE:
            self.model_cache.popitem(last=False)
        torch.cuda.synchronize(self.device)
        return False

    def predict(self, request: dict[str, Any]) -> dict[str, Any]:
        input_path = path_under_root(str(request["input_path"]), self.exchange_root)
        output_path = path_under_root(str(request["output_path"]), self.exchange_root)
        model_path = Path(str(request["model_path"]))
        batch_size = int(request["batch_size"])
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        cache_hit = self.load_model(model_path)
        assert self.model is not None and self.input_dim is not None and self.n_classes is not None

        array = np.load(input_path, mmap_mode="r")
        if array.ndim != 2 or int(array.shape[1]) != self.input_dim:
            raise ValueError(
                f"Frozen MLP input mismatch: observed={array.shape}, expected=(*, {self.input_dim})"
            )
        probabilities: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, int(array.shape[0]), batch_size):
                batch_np = np.ascontiguousarray(array[start : start + batch_size], dtype=np.float32)
                batch = torch.as_tensor(batch_np, dtype=torch.float32, device=self.device)
                probabilities.append(torch.softmax(self.model(batch), dim=1).cpu().numpy())
        torch.cuda.synchronize(self.device)
        result = np.concatenate(probabilities, axis=0).astype(np.float32, copy=False)
        if result.shape != (int(array.shape[0]), self.n_classes):
            raise RuntimeError(f"Frozen MLP output mismatch: observed={result.shape}")
        if not np.isfinite(result).all():
            raise RuntimeError("Frozen MLP CUDA inference returned non-finite probabilities")

        temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
        with temporary_output.open("wb") as handle:
            np.save(handle, result)
        os.replace(temporary_output, output_path)
        return {
            "status": "ok",
            "shape": list(result.shape),
            "device": "cuda",
            "model_name": self.model_path.name if self.model_path else "",
            "model_cache_hit": bool(cache_hit),
            "model_cache_size": len(self.model_cache),
        }

    def clear_model_cache(self) -> dict[str, Any]:
        cached_models = len(self.model_cache)
        self.model = None
        self.model_path = None
        self.input_dim = None
        self.n_classes = None
        self.model_cache.clear()
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        return {
            "status": "ok",
            "device": "cuda",
            "cleared_models": cached_models,
            "model_cache_size": 0,
        }


def run_cuda_worker_mode(exchange_root_arg: str, seed: int = 42) -> int:
    """Run persistent JSONL CUDA-only inference loop (no CPU fallback)."""
    exchange_root = Path(exchange_root_arg).resolve()
    if not exchange_root.is_dir():
        raise FileNotFoundError(exchange_root)
    device = configure_cuda(seed)
    runner = FrozenMLPRunner(device, exchange_root)
    emit(
        {
            "status": "ready",
            "device": "cuda",
            "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "seed": int(seed),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "matmul_preflight": "passed",
            "model_cache_capacity": MODEL_CACHE_SIZE,
        }
    )

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            operation = request.get("op")
            if operation == "shutdown":
                emit({"status": "bye"})
                return 0
            if operation == "clear_model_cache":
                emit(runner.clear_model_cache())
                continue
            if operation != "predict":
                raise ValueError(f"Unsupported worker operation: {operation}")
            emit(runner.predict(request))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({"status": "error", "error_type": type(exc).__name__})
            return 2
    return 0


# ── CLI Entrypoint ───────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("train", "cuda-worker"),
        default=None,
        help="Execution mode: 'train' (isolated training) or 'cuda-worker' (persistent CUDA inference).",
    )
    parser.add_argument(
        "--cuda-worker",
        action="store_true",
        help="Alias for --mode cuda-worker.",
    )
    parser.add_argument(
        "--exchange-root",
        default=None,
        help="Exchange directory for --mode cuda-worker.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for --mode cuda-worker (default: 42).",
    )
    parser.add_argument(
        "train_args",
        nargs="*",
        help="Positional arguments for --mode train: <in.npz> <out.npy> <n_classes> [model_out.pt] [random_seed]",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    mode = args.mode
    if args.cuda_worker:
        if mode is not None and mode != "cuda-worker":
            raise ValueError("Cannot combine --cuda-worker with --mode train")
        mode = "cuda-worker"
    if mode is None:
        if args.exchange_root is not None:
            mode = "cuda-worker"
        elif args.train_args:
            mode = "train"
        else:
            raise SystemExit(
                "Usage: codex_mlp_worker.py --mode train <in.npz> <out.npy> <n_classes> [model_out.pt] [random_seed] "
                "OR codex_mlp_worker.py --mode cuda-worker --exchange-root <dir> [--seed 42]"
            )

    if mode == "cuda-worker":
        if not args.exchange_root:
            raise SystemExit("--exchange-root is required for --mode cuda-worker")
        return run_cuda_worker_mode(args.exchange_root, seed=int(args.seed))

    if len(args.train_args) < 3:
        raise SystemExit(
            "Usage: codex_mlp_worker.py --mode train "
            "<in_file.npz> <out_file.npy> <n_classes> [model_out.pt] [random_seed]"
        )
    in_file = args.train_args[0]
    out_file = args.train_args[1]
    n_classes = int(args.train_args[2])
    model_out = args.train_args[3] if len(args.train_args) >= 4 else None
    random_seed = int(args.train_args[4]) if len(args.train_args) >= 5 else 42
    return run_train_mode(
        in_file=in_file,
        out_file=out_file,
        n_classes=n_classes,
        model_out=model_out,
        random_seed=random_seed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
