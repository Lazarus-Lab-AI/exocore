#!/usr/bin/env python3
"""TTT-Discover Ephemeral Zero-Base-Mutation LoRA Test-Time Adapter Engine (Pure NumPy).

Grounded in Stanford / NVIDIA / UCSD "Learning to Discover at Test Time"
(TTT-Discover, arXiv:2601.16175) and hardened for 0.0% base weight mutation on
both CPU validation and 4x NVIDIA V100 32GB (Volta sm_70, 128 GB HBM2) rigs.
Implemented in pure Python 3.13 stdlib + NumPy ONLY (zero heavy ML frameworks).

Core Architecture:
1. Pure-NumPy Differentiable Transformer & Zero-Mutation Ephemeral LoRA Sidecar
   (`Linear`, `EphemeralLoRALinear`, `attach_ephemeral_lora`, `detach_ephemeral_lora`):
   - Wraps target `Linear` modules in-place by reference without copying frozen
     base weights, adding low-rank sidecars:
         Delta_W = (alpha / r) * B @ A
     with A ~ N(0, sigma^2) and B = 0, guaranteeing bit-exact zero perturbation
     at step 0 (output diff == 0.0) while preserving exact analytical gradients
     on (A, B) via full reverse-mode backpropagation through causal attention,
     LayerNorm, GELU MLP, and output projection.
   - Strictly freezes every base parameter (`requires_grad = False`) and forbids
     in-place weight merging into base tensors.
   - Snapshots canonical SHA-256 digests of ALL base parameters and buffers
     before attachment and cryptographically verifies bit-exact equality before,
     during, and after `try/finally` detachment (`base_weight_mutation == 0.0`).

2. Entropic Advantage / Verifier-Guided Test-Time RL (`TTTDiscoverSession`):
   - Optimizes a single hard discovery problem against a deterministic
     `verifier_reward_fn(candidate) -> float`.
   - Replaces average-reward RL with exponentially tilted entropic weights:
         w_i = exp(beta * (R_i - R_max)) / sum_j exp(beta * (R_j - R_max))
     and variance-reduced entropic advantages A_i = w_i - 1/N (supporting both
     fixed beta and adaptive KL-target beta from arXiv:2601.16175), focusing
     gradient updates onto the maximum-reward discovery tail.
   - Anchors the adapted policy to the exact frozen base policy via analytical
     per-step KL divergence D_KL(pi_theta || pi_base) and its exact logit
     gradient, computed cleanly by temporarily bypassing the LoRA sidecar
     (`disable_ephemeral_lora`) with zero weight copies.
   - Maintains a deterministic best-ever `VerifiedArchive`, automatically
     detaches and discards LoRA weights in a `try/finally` block, and seals a
     tamper-evident SHA-256 discovery receipt (`exocore.ttt_discover_receipt.v1`).

3. 4x V100 (Volta sm_70) Readiness Config (`V100TTTDiscoverConfig`):
   - Strictly forbids `bfloat16` (Volta sm_70 Tensor Cores support FP16/FP32
     only and lack native BF16 MMA instructions) and CUDA 13.x (which dropped
     sm_70 support).
   - Enforces FP16/FP32 base weights + FP32 LoRA master weights and provides
     accurate VRAM budget estimation across ranks r in {4, 8, 16, 32}.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import hmac
import json
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

CandidateSeq = Tuple[int, ...]
VerifierRewardFn = Callable[[CandidateSeq], float]

SUPPORTED_SM70_DTYPES: Dict[str, np.dtype] = {
    "float16": np.dtype(np.float16),
    "fp16": np.dtype(np.float16),
    "half": np.dtype(np.float16),
    "float32": np.dtype(np.float32),
    "fp32": np.dtype(np.float32),
    "float": np.dtype(np.float32),
}

FORBIDDEN_SM70_DTYPE_NAMES = frozenset({"bfloat16", "bf16"})

SCHEMA_VERSION = "exocore.ttt_discover_receipt.v1"
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_GELU_COEF = 0.044715


class BaseWeightMutationError(RuntimeError):
    """Raised whenever any frozen base weight bit mutates or an illegal merge is attempted."""


class VoltaPrecisionError(ValueError):
    """Raised when an unsupported dtype (notably bfloat16) or CUDA version is requested for Volta sm_70."""


# ---------------------------------------------------------------------------
# 0. Pure-NumPy Differentiable Parameter, Module & Optimizer Primitives
# ---------------------------------------------------------------------------


class Parameter:
    """Lightweight NumPy parameter wrapper with explicit gradient buffer and freeze flag."""

    def __init__(self, data: np.ndarray, *, requires_grad: bool = True) -> None:
        self.data: np.ndarray = np.ascontiguousarray(data)
        self.requires_grad: bool = bool(requires_grad)
        self.grad: Optional[np.ndarray] = None

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(int(d) for d in self.data.shape)

    @property
    def dtype(self) -> np.dtype:
        return self.data.dtype

    @property
    def ndim(self) -> int:
        return int(self.data.ndim)

    def numel(self) -> int:
        return int(self.data.size)

    def requires_grad_(self, mode: bool = True) -> "Parameter":
        self.requires_grad = bool(mode)
        if not self.requires_grad:
            self.grad = None
        return self

    def zero_(self) -> "Parameter":
        self.data.fill(0)
        return self

    def accumulate_grad(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        g = np.asarray(grad, dtype=np.float64)
        if self.grad is None:
            self.grad = g.copy()
        else:
            self.grad += g


class Module:
    """Minimal pure-NumPy neural module container with recursive parameter & child discovery."""

    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if "_parameters" in self.__dict__:
            self._parameters.pop(name, None)
            self._buffers.pop(name, None)
            self._modules.pop(name, None)
            if isinstance(value, Parameter):
                self._parameters[name] = value
            elif isinstance(value, Module):
                self._modules[name] = value
        object.__setattr__(self, name, value)

    def register_buffer(self, name: str, tensor: Optional[np.ndarray]) -> None:
        self._buffers[name] = np.ascontiguousarray(tensor) if tensor is not None else None
        object.__setattr__(self, name, self._buffers[name])

    def train(self, mode: bool = True) -> "Module":
        self.training = bool(mode)
        for child in self._modules.values():
            if child is not None:
                child.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def named_children(self) -> Iterator[Tuple[str, "Module"]]:
        for name, mod in self._modules.items():
            if mod is not None:
                yield name, mod

    def named_modules(self, prefix: str = "") -> Iterator[Tuple[str, "Module"]]:
        yield prefix, self
        for name, mod in self._modules.items():
            if mod is None:
                continue
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from mod.named_modules(sub_prefix)

    def modules(self) -> Iterator["Module"]:
        for _, mod in self.named_modules():
            yield mod

    def named_parameters(self, *, recurse: bool = True, prefix: str = "") -> Iterator[Tuple[str, Parameter]]:
        for name, param in self._parameters.items():
            if param is not None:
                full = f"{prefix}.{name}" if prefix else name
                yield full, param
        if recurse:
            for mname, mod in self._modules.items():
                if mod is None:
                    continue
                sub_prefix = f"{prefix}.{mname}" if prefix else mname
                yield from mod.named_parameters(recurse=True, prefix=sub_prefix)

    def parameters(self, *, recurse: bool = True) -> Iterator[Parameter]:
        for _, p in self.named_parameters(recurse=recurse):
            yield p

    def named_buffers(self, *, recurse: bool = True, prefix: str = "") -> Iterator[Tuple[str, np.ndarray]]:
        for name, buf in self._buffers.items():
            if buf is not None:
                full = f"{prefix}.{name}" if prefix else name
                yield full, buf
        if recurse:
            for mname, mod in self._modules.items():
                if mod is None:
                    continue
                sub_prefix = f"{prefix}.{mname}" if prefix else mname
                yield from mod.named_buffers(recurse=True, prefix=sub_prefix)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)


class ModuleList(Module):
    """Indexed container of pure-NumPy submodules supporting integer attribute lookup."""

    def __init__(self, modules: Sequence[Module] = ()) -> None:
        super().__init__()
        self._list: List[Module] = []
        for idx, mod in enumerate(modules):
            self._list.append(mod)
            setattr(self, str(idx), mod)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._list)

    def __len__(self) -> int:
        return len(self._list)

    def __getitem__(self, idx: int) -> Module:
        return self._list[idx]

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name.isdigit() and "_list" in self.__dict__:
            idx = int(name)
            if 0 <= idx < len(self._list):
                self._list[idx] = value


class Linear(Module):
    """Exact pure-NumPy affine layer `y = x @ W^T + b` with analytical backward pass."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        dtype: np.dtype | type = np.float32,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        dt = np.dtype(dtype)
        g = rng if rng is not None else np.random.default_rng(0)
        bound = 1.0 / math.sqrt(max(1, self.in_features))
        w = g.uniform(-bound, bound, size=(self.out_features, self.in_features)).astype(dt)
        self.weight = Parameter(w, requires_grad=True)
        if bias:
            b = g.uniform(-bound, bound, size=(self.out_features,)).astype(dt)
            self.bias: Optional[Parameter] = Parameter(b, requires_grad=True)
        else:
            self.bias = None
        self._cache_x: Optional[np.ndarray] = None

    def forward(self, x: np.ndarray, *, record_cache: bool = False) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if record_cache:
            self._cache_x = x_arr
        w = self.weight.data.astype(np.float64, copy=False)
        out = x_arr @ w.T
        if self.bias is not None:
            out = out + self.bias.data.astype(np.float64, copy=False)
        return out

    def backward(self, dy: np.ndarray) -> np.ndarray:
        assert self._cache_x is not None
        x_arr = self._cache_x
        dy_arr = np.asarray(dy, dtype=np.float64)
        x_2d = x_arr.reshape(-1, self.in_features)
        dy_2d = dy_arr.reshape(-1, self.out_features)
        if self.weight.requires_grad:
            self.weight.accumulate_grad(dy_2d.T @ x_2d)
        if self.bias is not None and self.bias.requires_grad:
            self.bias.accumulate_grad(np.sum(dy_2d, axis=0))
        w = self.weight.data.astype(np.float64, copy=False)
        return (dy_2d @ w).reshape(x_arr.shape)


class LayerNorm(Module):
    """Exact pure-NumPy LayerNorm with analytical backward pass."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5, dtype: np.dtype | type = np.float32) -> None:
        super().__init__()
        self.normalized_shape = int(normalized_shape)
        self.eps = float(eps)
        dt = np.dtype(dtype)
        self.weight = Parameter(np.ones((self.normalized_shape,), dtype=dt), requires_grad=True)
        self.bias = Parameter(np.zeros((self.normalized_shape,), dtype=dt), requires_grad=True)
        self._cache: Optional[Tuple[np.ndarray, np.ndarray]] = None

    def forward(self, x: np.ndarray, *, record_cache: bool = False) -> np.ndarray:
        x_f = np.asarray(x, dtype=np.float64)
        mean = np.mean(x_f, axis=-1, keepdims=True)
        diff = x_f - mean
        var = np.mean(diff * diff, axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = diff * inv_std
        if record_cache:
            self._cache = (x_hat, inv_std)
        gamma = self.weight.data.astype(np.float64, copy=False)
        beta = self.bias.data.astype(np.float64, copy=False)
        return x_hat * gamma + beta

    def backward(self, dy: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        x_hat, inv_std = self._cache
        dy_f = np.asarray(dy, dtype=np.float64)
        gamma = self.weight.data.astype(np.float64, copy=False)
        if self.weight.requires_grad:
            axes = tuple(range(dy_f.ndim - 1))
            self.weight.accumulate_grad(np.sum(dy_f * x_hat, axis=axes))
        if self.bias.requires_grad:
            axes = tuple(range(dy_f.ndim - 1))
            self.bias.accumulate_grad(np.sum(dy_f, axis=axes))
        dy_hat = dy_f * gamma
        mean_dy = np.mean(dy_hat, axis=-1, keepdims=True)
        mean_dy_xhat = np.mean(dy_hat * x_hat, axis=-1, keepdims=True)
        return inv_std * (dy_hat - mean_dy - x_hat * mean_dy_xhat)


class Embedding(Module):
    """Pure-NumPy lookup embedding table."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        dtype: np.dtype | type = np.float32,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        g = rng if rng is not None else np.random.default_rng(0)
        w = g.normal(0.0, 1.0 / math.sqrt(max(1, self.embedding_dim)), size=(self.num_embeddings, self.embedding_dim))
        self.weight = Parameter(w.astype(np.dtype(dtype)), requires_grad=True)

    def forward(self, indices: np.ndarray) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        return self.weight.data[idx].astype(np.float64, copy=False)


def _gelu_forward(x: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    u = _SQRT_2_OVER_PI * (x + _GELU_COEF * (x * x * x))
    t = np.tanh(u)
    return 0.5 * x * (1.0 + t), (x, t)


def _gelu_backward(dy: np.ndarray, cache: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    x, t = cache
    du_dx = _SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_COEF * (x * x))
    dgelu = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du_dx
    return dy * dgelu


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def _log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - lse


def clip_grad_norm_(parameters: Sequence[Parameter], max_norm: float) -> float:
    """Clip global L2 norm of parameter gradients in-place and return pre-clip norm."""
    sq_sum = 0.0
    grads: List[Parameter] = []
    for p in parameters:
        if p.grad is not None:
            sq_sum += float(np.sum(p.grad * p.grad))
            grads.append(p)
    total_norm = math.sqrt(sq_sum)
    if max_norm > 0.0 and total_norm > max_norm:
        scale = float(max_norm) / (total_norm + 1e-12)
        for p in grads:
            assert p.grad is not None
            p.grad *= scale
    return total_norm


class AdamWOptimizer:
    """Exact pure-NumPy decoupled AdamW optimizer updating strictly bound trainable parameters."""

    def __init__(
        self,
        params: Sequence[Parameter],
        *,
        lr: float = 1e-2,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params: List[Parameter] = list(params)
        self.lr = float(lr)
        self.beta1 = float(betas[0])
        self.beta2 = float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_count: int = 0
        self._m: List[np.ndarray] = [np.zeros_like(p.data, dtype=np.float64) for p in self.params]
        self._v: List[np.ndarray] = [np.zeros_like(p.data, dtype=np.float64) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad = None

    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        for idx, p in enumerate(self.params):
            if not p.requires_grad or p.grad is None:
                continue
            g = p.grad.astype(np.float64, copy=False)
            m = self._m[idx]
            v = self._v[idx]
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * (g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            w_f64 = p.data.astype(np.float64)
            if self.weight_decay != 0.0:
                w_f64 *= (1.0 - self.lr * self.weight_decay)
            w_f64 -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps))
            p.data = np.ascontiguousarray(w_f64.astype(p.data.dtype))


# ---------------------------------------------------------------------------
# 1. Volta sm_70 (4x V100 32GB) Readiness & VRAM Budget Estimator
# ---------------------------------------------------------------------------


def resolve_sm70_dtype(dtype_spec: Union[str, np.dtype, type], *, field_name: str = "dtype") -> np.dtype:
    """Validate and resolve a dtype strictly permitted on NVIDIA Volta sm_70 (FP16 / FP32 only)."""
    if isinstance(dtype_spec, str):
        normalized = dtype_spec.strip().lower()
        if normalized in FORBIDDEN_SM70_DTYPE_NAMES or "bfloat" in normalized or "bf16" in normalized:
            raise VoltaPrecisionError(
                f"{field_name}={dtype_spec!r} is forbidden on Volta sm_70 (V100): "
                "GV100 Tensor Cores support FP16/FP32 only and lack native BF16 hardware."
            )
        if normalized not in SUPPORTED_SM70_DTYPES:
            raise VoltaPrecisionError(
                f"{field_name}={dtype_spec!r} is unsupported for Volta sm_70; "
                "allowed dtypes are 'float16' and 'float32'."
            )
        return SUPPORTED_SM70_DTYPES[normalized]

    try:
        dt = np.dtype(dtype_spec)
    except Exception as exc:
        raise VoltaPrecisionError(
            f"{field_name} must be a str or numpy dtype, got {type(dtype_spec).__name__}"
        ) from exc

    if dt not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise VoltaPrecisionError(
            f"{field_name}={dt} is not an allowed Volta sm_70 training/compute dtype; "
            "use float16 or float32."
        )
    return dt


def _canonical_dtype_name(dtype: np.dtype | type) -> str:
    dt = np.dtype(dtype)
    if dt == np.dtype(np.float16):
        return "float16"
    if dt == np.dtype(np.float32):
        return "float32"
    return str(dt)


@dataclass(frozen=True)
class VRAMBudgetEstimate:
    """Detailed VRAM budget breakdown for ephemeral LoRA test-time adaptation on 4x V100."""

    rank: int
    num_gpus: int
    vram_per_gpu_gb: float
    total_vram_capacity_gb: float
    adapted_layer_count: int
    base_param_count: int
    lora_param_count: int
    lora_to_base_ratio: float
    base_weights_gb: float
    lora_weights_gb: float
    lora_gradients_gb: float
    optimizer_states_gb: float
    activations_and_kv_gb: float
    cuda_context_reserve_gb: float
    total_estimated_vram_gb: float
    per_gpu_estimated_vram_gb: float
    headroom_gb: float
    lora_total_overhead_mb: float
    fits_cluster: bool

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class V100TTTDiscoverConfig:
    """4x NVIDIA V100 32GB (Volta sm_70, 128 GB HBM2) readiness & precision guardrail config."""

    compute_capability: str = "sm_70"
    num_gpus: int = 4
    vram_per_gpu_gb: float = 32.0
    base_dtype: str = "float16"
    lora_master_dtype: str = "float32"
    autocast_dtype: str = "float16"
    cuda_toolkit_major: int = 12
    rank: int = 16
    alpha: float = 32.0
    use_grad_scaler: bool = True
    activation_checkpointing: bool = True
    per_gpu_power_cap_w: int = 180
    max_hbm2_temp_c: int = 85
    cuda_context_reserve_per_gpu_gb: float = 1.25

    def __post_init__(self) -> None:
        if self.compute_capability.strip().lower() != "sm_70":
            raise VoltaPrecisionError(
                f"V100TTTDiscoverConfig requires compute_capability='sm_70', got {self.compute_capability!r}"
            )
        base_dt = resolve_sm70_dtype(self.base_dtype, field_name="base_dtype")
        master_dt = resolve_sm70_dtype(self.lora_master_dtype, field_name="lora_master_dtype")
        auto_dt = resolve_sm70_dtype(self.autocast_dtype, field_name="autocast_dtype")
        object.__setattr__(self, "base_dtype", _canonical_dtype_name(base_dt))
        object.__setattr__(self, "lora_master_dtype", _canonical_dtype_name(master_dt))
        object.__setattr__(self, "autocast_dtype", _canonical_dtype_name(auto_dt))

        if self.num_gpus < 1:
            raise ValueError(f"num_gpus must be >= 1, got {self.num_gpus}")
        if self.vram_per_gpu_gb <= 0.0:
            raise ValueError(f"vram_per_gpu_gb must be > 0, got {self.vram_per_gpu_gb}")
        if self.rank < 1:
            raise ValueError(f"rank must be >= 1, got {self.rank}")
        if self.alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {self.alpha}")
        if self.cuda_toolkit_major >= 13 or self.cuda_toolkit_major < 11:
            raise VoltaPrecisionError(
                f"cuda_toolkit_major={self.cuda_toolkit_major} is incompatible with Volta sm_70: "
                "use CUDA 11.x or 12.x (CUDA 13 dropped sm_70 support)."
            )

    @property
    def total_vram_gb(self) -> float:
        return self.num_gpus * self.vram_per_gpu_gb

    @property
    def np_base_dtype(self) -> np.dtype:
        return resolve_sm70_dtype(self.base_dtype, field_name="base_dtype")

    @property
    def np_lora_master_dtype(self) -> np.dtype:
        return resolve_sm70_dtype(self.lora_master_dtype, field_name="lora_master_dtype")

    @property
    def np_autocast_dtype(self) -> np.dtype:
        return resolve_sm70_dtype(self.autocast_dtype, field_name="autocast_dtype")

    def estimate_vram_budget(
        self,
        *,
        rank: Optional[int] = None,
        num_layers: int = 40,
        hidden_size: int = 5120,
        intermediate_size: int = 13824,
        adapted_linear_shapes: Optional[Sequence[Tuple[int, int]]] = None,
        base_param_count: Optional[int] = None,
        base_bytes_per_param: Optional[float] = None,
        batch_size: int = 8,
        seq_len: int = 2048,
        optimizer: str = "adamw",
    ) -> VRAMBudgetEstimate:
        """Estimate cluster and per-GPU VRAM footprint for ephemeral LoRA TTT-Discover."""
        r = self.rank if rank is None else int(rank)
        if r < 1:
            raise ValueError(f"rank must be >= 1, got {r}")

        if adapted_linear_shapes is not None:
            shapes = [(int(d_in), int(d_out)) for d_in, d_out in adapted_linear_shapes]
            inferred_base_params = sum(d_in * d_out for d_in, d_out in shapes)
        else:
            per_layer_shapes = [
                (hidden_size, hidden_size),
                (hidden_size, hidden_size),
                (hidden_size, hidden_size),
                (hidden_size, hidden_size),
                (hidden_size, intermediate_size),
                (hidden_size, intermediate_size),
                (intermediate_size, hidden_size),
            ]
            shapes = per_layer_shapes * num_layers
            inferred_base_params = sum(d_in * d_out for d_in, d_out in shapes)

        total_base_params = int(base_param_count) if base_param_count is not None else inferred_base_params
        if base_bytes_per_param is None:
            base_bpp = 2.0 if self.np_base_dtype == np.dtype(np.float16) else 4.0
        else:
            base_bpp = float(base_bytes_per_param)

        master_bpp = 4.0 if self.np_lora_master_dtype == np.dtype(np.float32) else 2.0
        act_bpp = 2.0 if self.np_autocast_dtype == np.dtype(np.float16) else 4.0

        lora_params = sum(r * (d_in + d_out) for d_in, d_out in shapes)
        opt_lower = optimizer.strip().lower()
        if opt_lower == "adamw":
            opt_bpp = 8.0
        elif opt_lower == "sgd":
            opt_bpp = 4.0
        else:
            raise ValueError(f"Unsupported optimizer {optimizer!r}; expected 'adamw' or 'sgd'")

        gib = float(1024 ** 3)
        mib = float(1024 ** 2)

        base_bytes = total_base_params * base_bpp
        lora_weight_bytes = lora_params * master_bpp
        lora_grad_bytes = lora_params * master_bpp
        opt_state_bytes = lora_params * opt_bpp

        kv_bytes = 2.0 * num_layers * batch_size * seq_len * hidden_size * act_bpp
        if self.activation_checkpointing:
            act_bytes = (num_layers + 6.0) * batch_size * seq_len * hidden_size * act_bpp
        else:
            act_bytes = 10.0 * num_layers * batch_size * seq_len * hidden_size * act_bpp
        lora_act_bytes = len(shapes) * batch_size * seq_len * r * act_bpp

        cuda_reserve_gb = self.num_gpus * self.cuda_context_reserve_per_gpu_gb
        base_gb = base_bytes / gib
        lora_w_gb = lora_weight_bytes / gib
        lora_g_gb = lora_grad_bytes / gib
        opt_gb = opt_state_bytes / gib
        act_kv_gb = (kv_bytes + act_bytes + lora_act_bytes) / gib

        total_gb = base_gb + lora_w_gb + lora_g_gb + opt_gb + act_kv_gb + cuda_reserve_gb
        per_gpu_gb = total_gb / self.num_gpus
        headroom_gb = self.total_vram_gb - total_gb
        lora_overhead_mb = (lora_weight_bytes + lora_grad_bytes + opt_state_bytes + lora_act_bytes) / mib

        return VRAMBudgetEstimate(
            rank=r,
            num_gpus=self.num_gpus,
            vram_per_gpu_gb=self.vram_per_gpu_gb,
            total_vram_capacity_gb=self.total_vram_gb,
            adapted_layer_count=len(shapes),
            base_param_count=total_base_params,
            lora_param_count=lora_params,
            lora_to_base_ratio=(lora_params / total_base_params) if total_base_params > 0 else 0.0,
            base_weights_gb=round(base_gb, 4),
            lora_weights_gb=round(lora_w_gb, 6),
            lora_gradients_gb=round(lora_g_gb, 6),
            optimizer_states_gb=round(opt_gb, 6),
            activations_and_kv_gb=round(act_kv_gb, 4),
            cuda_context_reserve_gb=round(cuda_reserve_gb, 4),
            total_estimated_vram_gb=round(total_gb, 4),
            per_gpu_estimated_vram_gb=round(per_gpu_gb, 4),
            headroom_gb=round(headroom_gb, 4),
            lora_total_overhead_mb=round(lora_overhead_mb, 3),
            fits_cluster=(total_gb <= self.total_vram_gb),
        )

    def estimate_vram_for_model(
        self,
        model: Module,
        *,
        rank: Optional[int] = None,
        target_modules: Optional[Sequence[str]] = None,
        batch_size: int = 8,
        seq_len: int = 128,
        optimizer: str = "adamw",
    ) -> VRAMBudgetEstimate:
        """Estimate VRAM footprint directly from an instantiated model's linear shapes."""
        shapes: List[Tuple[int, int]] = []
        base_params = 0
        for name, mod in _iter_canonical_named_modules(model):
            if isinstance(mod, Linear) and _matches_target_modules(name, target_modules):
                shapes.append((mod.in_features, mod.out_features))
        for _, tensor in iter_canonical_base_tensors(model, include_buffers=False):
            base_params += int(tensor.size)
        max_dim = max((max(a, b) for a, b in shapes), default=64)
        return self.estimate_vram_budget(
            rank=rank,
            num_layers=max(1, len(shapes) // 4),
            hidden_size=max_dim,
            adapted_linear_shapes=shapes,
            base_param_count=base_params,
            batch_size=batch_size,
            seq_len=seq_len,
            optimizer=optimizer,
        )

    def sweep_rank_vram_budgets(
        self,
        ranks: Sequence[int] = (4, 8, 16, 32),
        **kwargs: Any,
    ) -> Dict[int, VRAMBudgetEstimate]:
        """Return VRAM budget estimates across LoRA ranks (default r in {4, 8, 16, 32})."""
        return {int(r): self.estimate_vram_budget(rank=int(r), **kwargs) for r in ranks}

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# 2. Cryptographic Base-Weight Hashing & Ephemeral Zero-Mutation LoRA Sidecar
# ---------------------------------------------------------------------------


def _tensor_exact_bytes(tensor: Union[Parameter, np.ndarray]) -> bytes:
    """Return exact IEEE-754 / raw memory bytes for any NumPy array without lossy conversion."""
    arr = tensor.data if isinstance(tensor, Parameter) else tensor
    c_arr = np.ascontiguousarray(arr)
    if c_arr.size == 0:
        return b""
    if c_arr.dtype == np.bool_:
        return c_arr.astype(np.uint8).tobytes()
    return c_arr.reshape(-1).view(np.uint8).tobytes()


def _hash_single_tensor(name: str, tensor: Union[Parameter, np.ndarray]) -> str:
    arr = tensor.data if isinstance(tensor, Parameter) else tensor
    h = hashlib.sha256()
    header = f"{name}|{str(arr.dtype)}|{tuple(int(d) for d in arr.shape)}|".encode("utf-8")
    h.update(header)
    h.update(_tensor_exact_bytes(arr))
    return h.hexdigest()


class EphemeralLoRALinear(Module):
    """Zero-base-mutation low-rank adapter sidecar wrapping a frozen `Linear` layer.

    Computes:
        y = W_base x + b_base + (alpha / r) * (dropout(x) @ A^T) @ B^T
    with:
        - `base_layer.weight.requires_grad == False` (and bias frozen if present)
        - A ~ N(0, init_std^2), B = 0 (bit-exact zero perturbation at step 0)
        - In-place merging into `base_layer` strictly forbidden.
    """

    def __init__(
        self,
        base_layer: Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        init_std: float = 0.02,
        master_dtype: Optional[Union[str, np.dtype, type]] = None,
        rng: Optional[np.random.Generator] = None,
        enforce_sm70_precision: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(base_layer, Linear):
            raise TypeError(f"EphemeralLoRALinear only wraps Linear, got {type(base_layer).__name__}")
        if rank < 1:
            raise ValueError(f"LoRA rank must be >= 1, got {rank}")
        if alpha <= 0.0:
            raise ValueError(f"LoRA alpha must be > 0, got {alpha}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"LoRA dropout must be in [0, 1), got {dropout}")
        if init_std <= 0.0:
            raise ValueError(f"LoRA init_std must be > 0, got {init_std}")

        base_dtype = base_layer.weight.dtype
        adapter_dtype = base_dtype if master_dtype is None else np.dtype(
            resolve_sm70_dtype(master_dtype, field_name="lora_master_dtype")
            if isinstance(master_dtype, str)
            else master_dtype
        )
        if enforce_sm70_precision:
            resolve_sm70_dtype(base_dtype, field_name="base_layer.weight.dtype")
            resolve_sm70_dtype(adapter_dtype, field_name="lora_master_dtype")

        self.base_layer: Linear = base_layer
        self._orig_weight_requires_grad: bool = bool(base_layer.weight.requires_grad)
        self._orig_bias_requires_grad: Optional[bool] = (
            bool(base_layer.bias.requires_grad) if base_layer.bias is not None else None
        )
        self.base_layer.weight.requires_grad_(False)
        if self.base_layer.bias is not None:
            self.base_layer.bias.requires_grad_(False)

        self.in_features: int = base_layer.in_features
        self.out_features: int = base_layer.out_features
        self.rank: int = int(rank)
        self.alpha: float = float(alpha)
        self.scaling: float = self.alpha / float(self.rank)
        self.dropout: float = float(dropout)
        self.init_std: float = float(init_std)
        self._adapter_enabled: bool = True
        self._dropout_rng: np.random.Generator = rng if rng is not None else np.random.default_rng(0)

        a_init = self._dropout_rng.normal(0.0, self.init_std, size=(self.rank, self.in_features)).astype(adapter_dtype)
        b_init = np.zeros((self.out_features, self.rank), dtype=adapter_dtype)

        self.lora_A = Parameter(a_init, requires_grad=True)
        self.lora_B = Parameter(b_init, requires_grad=True)
        self._cache: Optional[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = None

    @property
    def adapter_enabled(self) -> bool:
        return self._adapter_enabled

    @adapter_enabled.setter
    def adapter_enabled(self, value: bool) -> None:
        self._adapter_enabled = bool(value)

    def lora_parameters(self) -> Tuple[Parameter, Parameter]:
        return (self.lora_A, self.lora_B)

    def effective_delta_weight(self) -> np.ndarray:
        """Materialize Delta_W = (alpha / r) * (B @ A) for inspection without mutating base."""
        b = self.lora_B.data.astype(np.float64, copy=False)
        a = self.lora_A.data.astype(np.float64, copy=False)
        return (b @ a) * self.scaling

    def adapter_delta_norm(self) -> float:
        """Frobenius norm ||(alpha / r) * B @ A||_F."""
        return float(np.linalg.norm(self.effective_delta_weight()))

    def merge_into_base(self) -> None:
        """Explicitly forbidden: ephemeral LoRA MUST NEVER mutate base weights."""
        raise BaseWeightMutationError(
            "In-place merging into base_layer.weight is strictly forbidden by the "
            "0.0% base-weight mutation invariant."
        )

    def forward(self, x: np.ndarray, *, record_cache: bool = False) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        base_out = self.base_layer.forward(x_arr, record_cache=record_cache)
        if not self._adapter_enabled:
            if record_cache:
                self._cache = None
            return base_out

        drop_mask: Optional[np.ndarray] = None
        x_in = x_arr
        if self.dropout > 0.0 and self.training:
            keep = 1.0 - self.dropout
            drop_mask = (self._dropout_rng.random(x_arr.shape) < keep).astype(np.float64) / keep
            x_in = x_arr * drop_mask

        a = self.lora_A.data.astype(np.float64, copy=False)
        b = self.lora_B.data.astype(np.float64, copy=False)
        hidden = x_in @ a.T
        delta = (hidden @ b.T) * self.scaling
        if record_cache:
            self._cache = (x_in, hidden, drop_mask)
        return base_out + delta

    def backward(self, dy: np.ndarray) -> np.ndarray:
        dy_arr = np.asarray(dy, dtype=np.float64)
        dx_base = self.base_layer.backward(dy_arr)
        if not self._adapter_enabled or self._cache is None:
            return dx_base

        x_in, hidden, drop_mask = self._cache
        dy_2d = dy_arr.reshape(-1, self.out_features)
        h_2d = hidden.reshape(-1, self.rank)
        x_2d = x_in.reshape(-1, self.in_features)

        a = self.lora_A.data.astype(np.float64, copy=False)
        b = self.lora_B.data.astype(np.float64, copy=False)

        if self.lora_B.requires_grad:
            self.lora_B.accumulate_grad(self.scaling * (dy_2d.T @ h_2d))
        d_hidden = self.scaling * (dy_2d @ b)
        if self.lora_A.requires_grad:
            self.lora_A.accumulate_grad(d_hidden.T @ x_2d)

        dx_lora = (d_hidden @ a).reshape(x_in.shape)
        if drop_mask is not None:
            dx_lora = dx_lora * drop_mask
        return dx_base + dx_lora

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.4f}, "
            f"enabled={self._adapter_enabled}"
        )


def _iter_canonical_named_modules(model: Module, prefix: str = "") -> Iterator[Tuple[str, Module]]:
    """Yield `(canonical_name, base_module)` transparently unwrapping `EphemeralLoRALinear`."""
    if isinstance(model, EphemeralLoRALinear):
        yield (prefix, model.base_layer)
        return
    yield (prefix, model)
    for child_name, child in model.named_children():
        full_name = f"{prefix}.{child_name}" if prefix else child_name
        yield from _iter_canonical_named_modules(child, full_name)


def iter_canonical_base_tensors(
    model: Module,
    *,
    include_buffers: bool = True,
) -> List[Tuple[str, np.ndarray]]:
    """Return sorted `(canonical_name, array)` for ALL base parameters (and buffers), excluding LoRA."""
    items: Dict[str, np.ndarray] = {}

    def _walk(module: Module, prefix: str) -> None:
        if isinstance(module, EphemeralLoRALinear):
            _walk(module.base_layer, prefix)
            return
        for pname, param in module.named_parameters(recurse=False):
            key = f"param:{prefix}.{pname}" if prefix else f"param:{pname}"
            items[key] = param.data
        if include_buffers:
            for bname, buf in module.named_buffers(recurse=False):
                if buf is not None:
                    key = f"buffer:{prefix}.{bname}" if prefix else f"buffer:{bname}"
                    items[key] = buf
        for cname, child in module.named_children():
            next_prefix = f"{prefix}.{cname}" if prefix else cname
            _walk(child, next_prefix)

    _walk(model, "")
    return sorted(items.items(), key=lambda kv: kv[0])


def snapshot_base_weight_hashes(
    model: Module,
    *,
    include_buffers: bool = True,
) -> Tuple[str, Dict[str, str]]:
    """Compute canonical aggregate SHA-256 and per-tensor SHA-256 map of ALL base weights."""
    per_tensor: Dict[str, str] = {}
    agg = hashlib.sha256()
    for canonical_name, tensor in iter_canonical_base_tensors(model, include_buffers=include_buffers):
        t_hash = _hash_single_tensor(canonical_name, tensor)
        per_tensor[canonical_name] = t_hash
        agg.update(f"{canonical_name}={t_hash}\n".encode("utf-8"))
    return agg.hexdigest(), per_tensor


def compute_base_weight_sha256(model: Module, *, include_buffers: bool = True) -> str:
    """Return canonical aggregate SHA-256 of ALL base model weights (excluding ephemeral LoRA)."""
    digest, _ = snapshot_base_weight_hashes(model, include_buffers=include_buffers)
    return digest


def _matches_target_modules(module_name: str, target_modules: Optional[Sequence[str]]) -> bool:
    if target_modules is None:
        return True
    leaf = module_name.rsplit(".", 1)[-1]
    for pattern in target_modules:
        if module_name == pattern or leaf == pattern or pattern in module_name:
            return True
    return False


@dataclass(frozen=True)
class BaseImmutabilityReport:
    """Cryptographic verification result for base model weight immutability."""

    expected_sha256: str
    observed_sha256: str
    base_weights_bit_identical: bool
    base_weight_mutation: float
    mutated_tensors: Tuple[str, ...]
    checked_tensor_count: int


@dataclass(frozen=True)
class DetachVerificationReport:
    """Result returned when detaching and discarding an ephemeral LoRA sidecar."""

    detached_module_names: Tuple[str, ...]
    remaining_lora_modules: int
    pre_attach_base_sha256: str
    post_detach_base_sha256: str
    base_weights_bit_identical: bool
    base_weight_mutation: float


@dataclass
class EphemeralLoRAAttachment:
    """Live handle tracking attached ephemeral LoRA sidecars and cryptographic base snapshots."""

    model: Module
    wrapped_modules: Dict[str, EphemeralLoRALinear]
    pre_attach_base_sha256: str
    pre_attach_tensor_hashes: Dict[str, str]
    original_requires_grad: Dict[str, bool]
    rank: int
    alpha: float
    include_buffers: bool = True
    attached: bool = True

    def lora_parameters(self) -> List[Parameter]:
        """Return ONLY ephemeral LoRA (A, B) parameters — never any base weight."""
        params: List[Parameter] = []
        for name in sorted(self.wrapped_modules.keys()):
            mod = self.wrapped_modules[name]
            params.append(mod.lora_A)
            params.append(mod.lora_B)
        return params

    @property
    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.lora_parameters())

    @property
    def frozen_base_param_count(self) -> int:
        return sum(int(t.size) for _, t in iter_canonical_base_tensors(self.model, include_buffers=False))

    def total_adapter_delta_norm(self) -> float:
        if not self.wrapped_modules:
            return 0.0
        sq_sum = sum(mod.adapter_delta_norm() ** 2 for mod in self.wrapped_modules.values())
        return math.sqrt(sq_sum)

    def verify_base_immutable(self, *, raise_on_mutation: bool = True) -> BaseImmutabilityReport:
        """Cryptographically verify zero bit-level mutation of ALL base parameters & buffers."""
        observed_sha, observed_map = snapshot_base_weight_hashes(
            self.model, include_buffers=self.include_buffers
        )
        mutated: List[str] = []
        all_keys = sorted(set(self.pre_attach_tensor_hashes.keys()) | set(observed_map.keys()))
        for key in all_keys:
            if self.pre_attach_tensor_hashes.get(key) != observed_map.get(key):
                mutated.append(key)

        identical = (observed_sha == self.pre_attach_base_sha256) and (len(mutated) == 0)
        mutation_fraction = 0.0 if identical else (len(mutated) / max(1, len(all_keys)))
        report = BaseImmutabilityReport(
            expected_sha256=self.pre_attach_base_sha256,
            observed_sha256=observed_sha,
            base_weights_bit_identical=identical,
            base_weight_mutation=mutation_fraction,
            mutated_tensors=tuple(mutated),
            checked_tensor_count=len(all_keys),
        )
        if raise_on_mutation and not identical:
            raise BaseWeightMutationError(
                f"Base model weight mutation detected! expected_sha256={self.pre_attach_base_sha256}, "
                f"observed_sha256={observed_sha}, mutated_tensors={mutated}"
            )
        return report


def _resolve_parent_and_attr(root: Module, dotted_name: str) -> Tuple[Module, str]:
    parts = dotted_name.split(".")
    parent: Any = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def attach_ephemeral_lora(
    model: Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    target_modules: Optional[Sequence[str]] = None,
    dropout: float = 0.0,
    init_std: float = 0.02,
    master_dtype: Optional[Union[str, np.dtype, type]] = None,
    seed: Optional[int] = None,
    v100_config: Optional[V100TTTDiscoverConfig] = None,
    include_buffers: bool = True,
) -> EphemeralLoRAAttachment:
    """Attach zero-mutation ephemeral LoRA sidecars to target `Linear` layers of `model`."""
    if any(isinstance(m, EphemeralLoRALinear) for m in model.modules()):
        raise RuntimeError("Model already has EphemeralLoRALinear adapters attached; detach first.")

    enforce_sm70 = v100_config is not None
    resolved_master_dtype: Optional[np.dtype] = None
    if master_dtype is not None:
        if enforce_sm70 or isinstance(master_dtype, str):
            resolved_master_dtype = resolve_sm70_dtype(master_dtype, field_name="master_dtype")
        else:
            resolved_master_dtype = np.dtype(master_dtype)
    elif v100_config is not None:
        resolved_master_dtype = v100_config.np_lora_master_dtype

    pre_sha, pre_hashes = snapshot_base_weight_hashes(model, include_buffers=include_buffers)

    orig_req_grad: Dict[str, bool] = {}
    for pname, param in model.named_parameters():
        orig_req_grad[pname] = bool(param.requires_grad)
        param.requires_grad_(False)

    targets: List[Tuple[str, Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, Linear) and name != "":
            if _matches_target_modules(name, target_modules):
                targets.append((name, mod))

    if not targets:
        for pname, param in model.named_parameters():
            if pname in orig_req_grad:
                param.requires_grad_(orig_req_grad[pname])
        raise ValueError(
            f"No Linear modules matched target_modules={target_modules!r} in {type(model).__name__}"
        )

    wrapped: Dict[str, EphemeralLoRALinear] = {}
    for idx, (dotted_name, linear_mod) in enumerate(targets):
        layer_rng = np.random.default_rng(int(seed) + idx * 1009) if seed is not None else np.random.default_rng()
        wrapper = EphemeralLoRALinear(
            linear_mod,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            init_std=init_std,
            master_dtype=resolved_master_dtype,
            rng=layer_rng,
            enforce_sm70_precision=enforce_sm70,
        )
        parent, attr = _resolve_parent_and_attr(model, dotted_name)
        setattr(parent, attr, wrapper)
        wrapped[dotted_name] = wrapper

    attachment = EphemeralLoRAAttachment(
        model=model,
        wrapped_modules=wrapped,
        pre_attach_base_sha256=pre_sha,
        pre_attach_tensor_hashes=pre_hashes,
        original_requires_grad=orig_req_grad,
        rank=rank,
        alpha=alpha,
        include_buffers=include_buffers,
        attached=True,
    )
    attachment.verify_base_immutable(raise_on_mutation=True)
    return attachment


def detach_ephemeral_lora(
    attachment: EphemeralLoRAAttachment,
    *,
    raise_on_mutation: bool = True,
) -> DetachVerificationReport:
    """Detach and discard all ephemeral LoRA sidecars, restoring the exact original base model."""
    model = attachment.model
    detached_names: List[str] = []

    if attachment.attached:
        ordered_names = sorted(
            attachment.wrapped_modules.keys(),
            key=lambda s: s.count("."),
            reverse=True,
        )
        for dotted_name in ordered_names:
            wrapper = attachment.wrapped_modules[dotted_name]
            parent, attr = _resolve_parent_and_attr(model, dotted_name)
            current = getattr(parent, attr)
            if current is wrapper:
                setattr(parent, attr, wrapper.base_layer)
                detached_names.append(dotted_name)
            wrapper.lora_A.zero_()
            wrapper.lora_B.zero_()
            wrapper.lora_A.grad = None
            wrapper.lora_B.grad = None

        attachment.wrapped_modules.clear()
        attachment.attached = False

        for pname, param in model.named_parameters():
            if pname in attachment.original_requires_grad:
                param.requires_grad_(attachment.original_requires_grad[pname])

    remaining = sum(1 for m in model.modules() if isinstance(m, EphemeralLoRALinear))
    immutability = attachment.verify_base_immutable(raise_on_mutation=raise_on_mutation)
    if remaining != 0 and raise_on_mutation:
        raise RuntimeError(f"Expected 0 EphemeralLoRALinear modules after detach, found {remaining}")

    return DetachVerificationReport(
        detached_module_names=tuple(sorted(detached_names)),
        remaining_lora_modules=remaining,
        pre_attach_base_sha256=attachment.pre_attach_base_sha256,
        post_detach_base_sha256=immutability.observed_sha256,
        base_weights_bit_identical=immutability.base_weights_bit_identical,
        base_weight_mutation=immutability.base_weight_mutation,
    )


@contextlib.contextmanager
def disable_ephemeral_lora(attachment: EphemeralLoRAAttachment) -> Iterator[None]:
    """Temporarily bypass all ephemeral LoRA sidecars to query the exact frozen base policy."""
    previous_states = {name: mod.adapter_enabled for name, mod in attachment.wrapped_modules.items()}
    try:
        for mod in attachment.wrapped_modules.values():
            mod.adapter_enabled = False
        yield
    finally:
        for name, mod in attachment.wrapped_modules.items():
            if name in previous_states:
                mod.adapter_enabled = previous_states[name]


@contextlib.contextmanager
def ephemeral_lora_context(
    model: Module,
    **attach_kwargs: Any,
) -> Iterator[EphemeralLoRAAttachment]:
    """Context manager guaranteeing `detach_ephemeral_lora` runs in `finally` even on exceptions."""
    attachment = attach_ephemeral_lora(model, **attach_kwargs)
    try:
        yield attachment
    finally:
        detach_ephemeral_lora(attachment, raise_on_mutation=True)


# ---------------------------------------------------------------------------
# 3. Entropic Advantage Weighting & KL Anchor Math (arXiv:2601.16175)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EntropicAdvantageResult:
    """Exponentially tilted entropic weights and variance-reduced advantages."""

    weights: np.ndarray
    advantages: np.ndarray
    effective_beta: float
    entropic_utility: float
    weight_kl_from_uniform: float
    effective_sample_size: float


def _kl_tilted_from_uniform(rewards_np: np.ndarray, beta: float) -> Tuple[np.ndarray, float]:
    n = rewards_np.shape[0]
    scaled = beta * (rewards_np - float(np.max(rewards_np)))
    log_z = float(np.log(np.sum(np.exp(scaled))))
    log_w = scaled - log_z
    w = np.exp(log_w)
    kl = float(np.sum(w * (log_w + math.log(n))))
    return w, max(0.0, kl)


def compute_entropic_weights_and_advantages(
    rewards: Union[np.ndarray, Sequence[float]],
    *,
    beta: float = 4.0,
    beta_mode: str = "fixed",
    target_entropic_kl: float = 0.6931471805599453,
    max_beta: float = 100.0,
    dtype: np.dtype | type = np.float32,
) -> EntropicAdvantageResult:
    """Compute TTT-Discover exponentially tilted entropic weights and advantages."""
    r_np = np.asarray(rewards, dtype=np.float64)
    if r_np.ndim != 1 or r_np.size < 1:
        raise ValueError(f"rewards must be a non-empty 1D array, got shape {tuple(r_np.shape)}")
    if not np.all(np.isfinite(r_np)):
        raise ValueError("rewards contain non-finite values (NaN or Inf)")
    if beta < 0.0:
        raise ValueError(f"beta must be >= 0, got {beta}")

    n = int(r_np.size)
    r_max = float(np.max(r_np))
    r_std = float(np.std(r_np))

    mode = beta_mode.strip().lower()
    if mode not in ("fixed", "adaptive_kl"):
        raise ValueError(f"beta_mode must be 'fixed' or 'adaptive_kl', got {beta_mode!r}")

    if n == 1 or r_std < 1e-12:
        eff_beta = 0.0 if mode == "adaptive_kl" else float(beta)
        w_np = np.full(n, 1.0 / n, dtype=np.float64)
        kl_u = 0.0
    elif mode == "fixed":
        eff_beta = float(beta)
        w_np, kl_u = _kl_tilted_from_uniform(r_np, eff_beta)
    else:
        max_possible_kl = max(0.0, math.log(n) - 1e-6)
        target_kl = min(max(0.0, float(target_entropic_kl)), max_possible_kl)
        lo = 0.0
        hi = min(float(max_beta), max(1.0, 50.0 / max(r_std, 1e-6)))
        _, kl_hi = _kl_tilted_from_uniform(r_np, hi)
        while kl_hi < target_kl and hi < float(max_beta):
            hi = min(float(max_beta), hi * 2.0)
            _, kl_hi = _kl_tilted_from_uniform(r_np, hi)
        if kl_hi <= target_kl:
            eff_beta = hi
            w_np, kl_u = _kl_tilted_from_uniform(r_np, eff_beta)
        else:
            for _ in range(48):
                mid = 0.5 * (lo + hi)
                _, kl_mid = _kl_tilted_from_uniform(r_np, mid)
                if kl_mid < target_kl:
                    lo = mid
                else:
                    hi = mid
            eff_beta = 0.5 * (lo + hi)
            w_np, kl_u = _kl_tilted_from_uniform(r_np, eff_beta)

    if eff_beta > 1e-12:
        entropic_utility = r_max + (
            math.log(float(np.mean(np.exp(eff_beta * (r_np - r_max))))) / eff_beta
        )
    else:
        entropic_utility = float(np.mean(r_np))

    ess = float(1.0 / max(float(np.sum(w_np * w_np)), 1e-30))
    adv_np = w_np - (1.0 / n)

    dt = np.dtype(dtype)
    return EntropicAdvantageResult(
        weights=w_np.astype(dt),
        advantages=adv_np.astype(dt),
        effective_beta=eff_beta,
        entropic_utility=entropic_utility,
        weight_kl_from_uniform=kl_u,
        effective_sample_size=ess,
    )


# ---------------------------------------------------------------------------
# 4. Autoregressive Causal Transformer Policy & Hard Discovery Benchmarks
# ---------------------------------------------------------------------------


class CausalSelfAttentionBlock(Module):
    """Pre-LN causal Transformer block using explicit `Linear` projections with exact backward."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mlp_ratio: int = 2,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        g = rng if rng is not None else np.random.default_rng(0)
        self.ln1 = LayerNorm(self.d_model)
        self.q_proj: Module = Linear(self.d_model, self.d_model, bias=False, rng=g)
        self.k_proj: Module = Linear(self.d_model, self.d_model, bias=False, rng=g)
        self.v_proj: Module = Linear(self.d_model, self.d_model, bias=False, rng=g)
        self.o_proj: Module = Linear(self.d_model, self.d_model, bias=False, rng=g)

        self.ln2 = LayerNorm(self.d_model)
        self.fc1: Module = Linear(self.d_model, self.d_model * mlp_ratio, bias=True, rng=g)
        self.fc2: Module = Linear(self.d_model * mlp_ratio, self.d_model, bias=True, rng=g)
        self._cache: Optional[Dict[str, Any]] = None

    def forward(self, x: np.ndarray, *, record_cache: bool = False) -> np.ndarray:
        bsz, seq_len, dim = x.shape
        h = self.ln1.forward(x, record_cache=record_cache)
        q = self.q_proj.forward(h, record_cache=record_cache).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj.forward(h, record_cache=record_cache).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj.forward(h, record_cache=record_cache).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        scores = np.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale
        causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=np.bool_), k=1)
        scores = np.where(causal_mask[None, None, :, :], -1e30, scores)
        attn = _softmax(scores, axis=-1)
        ctx = np.matmul(attn, v).transpose(0, 2, 1, 3).reshape(bsz, seq_len, dim)
        x1 = x + self.o_proj.forward(ctx, record_cache=record_cache)

        h2 = self.ln2.forward(x1, record_cache=record_cache)
        fc1_out = self.fc1.forward(h2, record_cache=record_cache)
        act, gelu_cache = _gelu_forward(fc1_out)
        y = x1 + self.fc2.forward(act, record_cache=record_cache)

        if record_cache:
            self._cache = {
                "bsz": bsz,
                "seq_len": seq_len,
                "dim": dim,
                "q": q,
                "k": k,
                "v": v,
                "attn": attn,
                "gelu_cache": gelu_cache,
            }
        return y

    def backward(self, dy: np.ndarray) -> np.ndarray:
        assert self._cache is not None
        c = self._cache
        bsz, seq_len, dim = c["bsz"], c["seq_len"], c["dim"]

        # MLP residual branch
        d_act = self.fc2.backward(dy)
        d_fc1 = _gelu_backward(d_act, c["gelu_cache"])
        d_h2 = self.fc1.backward(d_fc1)
        dx1 = dy + self.ln2.backward(d_h2)

        # Attention residual branch
        d_ctx = self.o_proj.backward(dx1).reshape(bsz, seq_len, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        q, k, v, attn = c["q"], c["k"], c["v"], c["attn"]
        d_attn = np.matmul(d_ctx, v.transpose(0, 1, 3, 2))
        d_v = np.matmul(attn.transpose(0, 1, 3, 2), d_ctx)

        # Exact softmax backward (upper-triangle masked positions have attn == 0)
        dot = np.sum(d_attn * attn, axis=-1, keepdims=True)
        d_scores = attn * (d_attn - dot)

        d_q = np.matmul(d_scores, k) * self.scale
        d_k = np.matmul(d_scores.transpose(0, 1, 3, 2), q) * self.scale

        d_q_flat = d_q.transpose(0, 2, 1, 3).reshape(bsz, seq_len, dim)
        d_k_flat = d_k.transpose(0, 2, 1, 3).reshape(bsz, seq_len, dim)
        d_v_flat = d_v.transpose(0, 2, 1, 3).reshape(bsz, seq_len, dim)

        dh = self.q_proj.backward(d_q_flat) + self.k_proj.backward(d_k_flat) + self.v_proj.backward(d_v_flat)
        return dx1 + self.ln1.backward(dh)


class CausalDiscoveryPolicy(Module):
    """Autoregressive discrete sequence policy built from pure-NumPy Transformer layers."""

    def __init__(
        self,
        *,
        vocab_size: int,
        seq_len: int,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        mlp_ratio: int = 2,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.bos_token_id = self.vocab_size
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)

        rng = np.random.default_rng(int(seed))
        self.token_emb = Embedding(self.vocab_size + 1, self.d_model, rng=rng)
        self.pos_emb = Embedding(self.seq_len, self.d_model, rng=rng)
        self.blocks = ModuleList(
            [CausalSelfAttentionBlock(self.d_model, self.n_heads, mlp_ratio=mlp_ratio, rng=rng) for _ in range(self.n_layers)]
        )
        self.ln_f = LayerNorm(self.d_model)
        self.lm_head: Module = Linear(self.d_model, self.vocab_size, bias=True, rng=rng)
        # Well-calibrated moderate-entropy base output head
        self.lm_head.weight.data = np.ascontiguousarray(
            rng.normal(0.0, 0.04, size=(self.vocab_size, self.d_model)).astype(np.float32)
        )
        assert self.lm_head.bias is not None
        self.lm_head.bias.data = np.zeros((self.vocab_size,), dtype=np.float32)

    def forward_logits(self, actions: np.ndarray, *, record_cache: bool = False) -> np.ndarray:
        """Compute next-token logits `(B, L, V)` for teacher-forced action sequences `(B, L)`."""
        act = np.asarray(actions, dtype=np.int64)
        bsz, length = act.shape
        if length > self.seq_len:
            raise ValueError(f"Sequence length {length} exceeds policy seq_len {self.seq_len}")
        bos = np.full((bsz, 1), self.bos_token_id, dtype=np.int64)
        inp_tokens = bos if length == 1 else np.concatenate([bos, act[:, :-1]], axis=1)
        pos = np.arange(length, dtype=np.int64)[None, :]
        x = self.token_emb.forward(inp_tokens) + self.pos_emb.forward(pos)
        for blk in self.blocks:
            x = blk.forward(x, record_cache=record_cache)
        x = self.ln_f.forward(x, record_cache=record_cache)
        return self.lm_head.forward(x, record_cache=record_cache)

    def backward_logits(self, d_logits: np.ndarray) -> np.ndarray:
        """Exact reverse-mode backpropagation from output logits through all blocks & LoRA adapters."""
        dx = self.lm_head.backward(d_logits)
        dx = self.ln_f.backward(dx)
        for blk in reversed(list(self.blocks)):
            dx = blk.backward(dx)
        return dx

    def forward(self, actions: np.ndarray, *, record_cache: bool = False) -> np.ndarray:
        return self.forward_logits(actions, record_cache=record_cache)

    def sample_sequences(
        self,
        batch_size: int,
        *,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        """Autoregressively sample `batch_size` discrete sequences `(B, seq_len)`."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        g = rng if rng is not None else np.random.default_rng()
        tokens = np.full((batch_size, 1), self.bos_token_id, dtype=np.int64)
        sampled = np.empty((batch_size, self.seq_len), dtype=np.int64)

        for step in range(self.seq_len):
            pos = np.arange(step + 1, dtype=np.int64)[None, :]
            x = self.token_emb.forward(tokens) + self.pos_emb.forward(pos)
            for blk in self.blocks:
                x = blk.forward(x, record_cache=False)
            x = self.ln_f.forward(x, record_cache=False)
            step_logits = self.lm_head.forward(x[:, -1, :], record_cache=False) / float(temperature)
            probs = _softmax(step_logits, axis=-1)
            cdf = np.cumsum(probs, axis=-1)
            cdf[:, -1] = 1.0
            u = g.random((batch_size, 1))
            next_tok = np.argmax(u <= cdf, axis=-1).astype(np.int64)
            sampled[:, step] = next_tok
            if step + 1 < self.seq_len:
                tokens = np.concatenate([tokens, next_tok[:, None]], axis=1)

        return sampled


# ---------------------------------------------------------------------------
# Hard Deterministic Combinatorial Verifier Benchmarks
# ---------------------------------------------------------------------------


def labs_merit_factor_verifier(sequence: Sequence[int]) -> float:
    """Low-Autocorrelation Binary Sequence (LABS) / Golay Merit Factor verifier."""
    arr = np.asarray(sequence, dtype=np.int64)
    length = int(arr.shape[0])
    if length < 2:
        return 0.0
    spins = np.where((arr % 2) == 1, 1, -1).astype(np.int64)
    energy = 0
    for lag in range(1, length):
        c_k = int(np.dot(spins[:-lag], spins[lag:]))
        energy += c_k * c_k
    if energy == 0:
        return float(length * length)
    return float((length * length) / (2.0 * energy))


class EpistaticCombinatorialVerifier:
    """Deterministic hard non-convex epistatic sequence discovery verifier over V^L.

    Combines:
      1. Positional target affinity (partial smooth signal),
      2. Long-range pairwise epistatic couplings (Ising/Potts interactions across distant sites),
      3. Contiguous nonlinear 3-gram & 4-gram structural motif discoveries,
      4. Anti-collapse diversity & entropy-parity penalty (constant sequences score terribly).

    Search space for default (L=16, V=6) is 6^16 ~= 2.82e12.
    """

    def __init__(self, *, seq_len: int = 16, vocab_size: int = 6, seed: int = 2026) -> None:
        if seq_len < 6:
            raise ValueError("seq_len must be >= 6")
        if vocab_size < 3:
            raise ValueError("vocab_size must be >= 3")
        self.seq_len = int(seq_len)
        self.vocab_size = int(vocab_size)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        base_cycle = np.arange(self.seq_len, dtype=np.int64) % self.vocab_size
        perm = rng.permutation(self.seq_len)
        self.target_seq: Tuple[int, ...] = tuple(int(base_cycle[i]) for i in perm)
        self.epistatic_pairs: List[Tuple[int, int, int, int, float]] = []
        for idx in range(self.seq_len):
            j = (idx + 3 + (idx % 4)) % self.seq_len
            if idx < j:
                self.epistatic_pairs.append(
                    (idx, j, self.target_seq[idx], self.target_seq[j], 0.45)
                )
        self.motifs_3: List[Tuple[int, Tuple[int, int, int], float]] = [
            (pos, self.target_seq[pos : pos + 3], 0.85)
            for pos in range(0, self.seq_len - 2, 3)
        ]
        self.motifs_4: List[Tuple[int, Tuple[int, int, int, int], float]] = [
            (pos, self.target_seq[pos : pos + 4], 1.40)
            for pos in range(1, self.seq_len - 3, 4)
        ]

    def __call__(self, sequence: Sequence[int]) -> float:
        seq = tuple(int(x) for x in sequence)
        if len(seq) != self.seq_len:
            raise ValueError(f"Expected sequence length {self.seq_len}, got {len(seq)}")

        site_score = sum(0.25 for a, b in zip(seq, self.target_seq) if a == b)

        pair_score = 0.0
        for i, j, ti, tj, weight in self.epistatic_pairs:
            if seq[i] == ti and seq[j] == tj:
                pair_score += weight
            elif seq[i] == ti or seq[j] == tj:
                pair_score -= 0.05

        motif_score = 0.0
        for pos, pat3, w3 in self.motifs_3:
            if seq[pos : pos + 3] == pat3:
                motif_score += w3
        for pos, pat4, w4 in self.motifs_4:
            if seq[pos : pos + 4] == pat4:
                motif_score += w4

        unique_ratio = len(set(seq)) / float(self.vocab_size)
        diversity_bonus = 1.2 * unique_ratio
        repeat_penalty = 0.25 * sum(1 for a, b in zip(seq[:-1], seq[1:]) if a == b)

        return float(max(0.01, site_score + pair_score + motif_score + diversity_bonus - repeat_penalty))

    @property
    def max_possible_reward(self) -> float:
        return self(self.target_seq)


# ---------------------------------------------------------------------------
# 5. Verified Discovery Archive & Tamper-Evident SHA-256 Receipt
# ---------------------------------------------------------------------------


def candidate_sha256(candidate: Sequence[int]) -> str:
    canonical = json.dumps([int(x) for x in candidate], separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class ArchiveEntry:
    candidate: CandidateSeq
    reward: float
    step_discovered: int
    candidate_hash: str


class VerifiedArchive:
    """Best-ever verified candidate archive (deduplicated, deterministic tie-breaking)."""

    def __init__(self, *, max_entries: int = 32) -> None:
        self.max_entries = max(1, int(max_entries))
        self._by_candidate: Dict[CandidateSeq, ArchiveEntry] = {}
        self.total_evaluated: int = 0

    def record(self, candidate: Sequence[int], reward: float, *, step: int) -> ArchiveEntry:
        cand = tuple(int(x) for x in candidate)
        rew = float(reward)
        self.total_evaluated += 1
        existing = self._by_candidate.get(cand)
        if existing is not None:
            return existing
        entry = ArchiveEntry(
            candidate=cand,
            reward=rew,
            step_discovered=int(step),
            candidate_hash=candidate_sha256(cand),
        )
        self._by_candidate[cand] = entry
        if len(self._by_candidate) > self.max_entries:
            ranked = sorted(
                self._by_candidate.values(),
                key=lambda e: (-e.reward, e.step_discovered, e.candidate),
            )
            self._by_candidate = {e.candidate: e for e in ranked[: self.max_entries]}
        return entry

    @property
    def best(self) -> Optional[ArchiveEntry]:
        if not self._by_candidate:
            return None
        return min(
            self._by_candidate.values(),
            key=lambda e: (-e.reward, e.step_discovered, e.candidate),
        )

    def top_k(self, k: int = 5) -> List[ArchiveEntry]:
        ranked = sorted(
            self._by_candidate.values(),
            key=lambda e: (-e.reward, e.step_discovered, e.candidate),
        )
        return ranked[:k]


@dataclass(frozen=True)
class StepTelemetry:
    step: int
    step_best_reward: float
    step_mean_reward: float
    archive_best_reward: float
    entropic_utility: float
    effective_beta: float
    effective_sample_size: float
    kl_seq_exact: float
    kl_per_token_exact: float
    kl_k3_estimate: float
    policy_entropy: float
    kl_coef: float
    lora_delta_norm: float
    loss: float

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _canonical_json_bytes(obj: Dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def seal_discovery_receipt(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Seal a discovery receipt dictionary with a tamper-evident canonical SHA-256 digest."""
    clean_payload = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    digest = hashlib.sha256(_canonical_json_bytes(clean_payload)).hexdigest()
    sealed = dict(clean_payload)
    sealed["receipt_sha256"] = digest
    return sealed


def verify_discovery_receipt(receipt: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Verify cryptographic integrity and core invariants of a sealed TTT-Discover receipt."""
    errors: List[str] = []
    if not isinstance(receipt, dict):
        return False, ["Receipt must be a dictionary"]

    recorded_sha = receipt.get("receipt_sha256")
    if not isinstance(recorded_sha, str) or len(recorded_sha) != 64:
        errors.append("Missing or malformed receipt_sha256")
    else:
        clean_payload = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        expected_sha = hashlib.sha256(_canonical_json_bytes(clean_payload)).hexdigest()
        if not hmac.compare_digest(recorded_sha, expected_sha):
            errors.append(
                f"Receipt SHA-256 mismatch (tampering detected): "
                f"recorded={recorded_sha}, computed={expected_sha}"
            )

    pre_sha = receipt.get("pre_attach_base_weight_sha256")
    mid_sha = receipt.get("mid_run_base_weight_sha256")
    post_sha = receipt.get("post_detach_base_weight_sha256")
    if not (isinstance(pre_sha, str) and len(pre_sha) == 64):
        errors.append("Invalid pre_attach_base_weight_sha256")
    if pre_sha != mid_sha or pre_sha != post_sha:
        errors.append("Base weight SHA-256 chain mismatch across pre/mid/post lifecycle")
    if receipt.get("base_weights_bit_identical") is not True:
        errors.append("base_weights_bit_identical is not True")
    if receipt.get("base_weight_mutation") != 0.0:
        errors.append(f"base_weight_mutation must be 0.0, got {receipt.get('base_weight_mutation')}")
    if receipt.get("lora_detached") is not True:
        errors.append("lora_detached is not True")

    best_cand = receipt.get("best_candidate")
    best_cand_sha = receipt.get("best_candidate_sha256")
    if isinstance(best_cand, list):
        computed_cand_sha = candidate_sha256(best_cand)
        if not isinstance(best_cand_sha, str) or not hmac.compare_digest(best_cand_sha, computed_cand_sha):
            errors.append("best_candidate_sha256 does not match best_candidate")
    else:
        errors.append("best_candidate must be a list of integers")

    init_best = receipt.get("initial_best_reward")
    final_best = receipt.get("final_best_reward")
    delta = receipt.get("improvement_delta")
    if isinstance(init_best, (int, float)) and isinstance(final_best, (int, float)):
        if final_best < init_best - 1e-12:
            errors.append("final_best_reward is lower than initial_best_reward")
        if isinstance(delta, (int, float)) and abs(delta - (final_best - init_best)) > 1e-6:
            errors.append("improvement_delta inconsistent with final_best_reward - initial_best_reward")
    else:
        errors.append("initial_best_reward and final_best_reward must be numeric")

    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# 6. TTT-Discover Verifier-Guided Test-Time RL Session (Pure NumPy)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TTTDiscoverConfig:
    """Hyperparameters for a single-problem TTT-Discover ephemeral LoRA session."""

    steps: int = 35
    batch_size: int = 32
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_init_std: float = 0.02
    target_modules: Optional[Tuple[str, ...]] = None
    learning_rate: float = 1.2e-2
    weight_decay: float = 0.0
    beta: float = 4.0
    beta_mode: str = "fixed"
    target_entropic_kl: float = 0.90
    kl_coef: float = 0.08
    adaptive_kl: bool = True
    kl_target_per_token: float = 0.35
    kl_coef_min: float = 0.02
    kl_coef_max: float = 2.0
    max_grad_norm: float = 1.0
    temperature: float = 1.0
    seed: int = 20261219
    verify_base_every_n_steps: int = 1
    archive_size: int = 32
    archive_replay_k: int = 0
    kl_adapt_up: float = 1.08
    kl_adapt_down: float = 0.96


@dataclass
class TTTDiscoverRunResult:
    """Complete result bundle returned by `TTTDiscoverSession.run()`."""

    best_candidate: CandidateSeq
    best_reward: float
    initial_best_reward: float
    initial_mean_reward: float
    final_step_mean_reward: float
    improvement_ratio: float
    archive: VerifiedArchive
    step_history: List[StepTelemetry]
    detach_report: DetachVerificationReport
    receipt: Dict[str, Any]


def _compute_loss_and_dlogits(
    adapted_logits_raw: np.ndarray,
    train_actions: np.ndarray,
    advantages: np.ndarray,
    base_log_probs_fresh: np.ndarray,
    n_fresh: int,
    kl_coef: float,
    temperature: float,
) -> Tuple[float, np.ndarray, float, float, float, float]:
    """Compute exact entropic PG + analytical KL loss and exact gradient w.r.t. raw logits."""
    inv_t = 1.0 / float(temperature)
    z = adapted_logits_raw * inv_t
    log_p = _log_softmax(z, axis=-1)
    p = np.exp(log_p)

    b_train, seq_len, vocab = z.shape
    b_idx = np.arange(b_train)[:, None]
    t_idx = np.arange(seq_len)[None, :]
    token_logp = log_p[b_idx, t_idx, train_actions]
    seq_logp = np.sum(token_logp, axis=-1)

    adv = np.asarray(advantages, dtype=np.float64)
    pg_loss = float(-np.sum(adv * seq_logp))

    # Exact d(pg_loss)/dz[b, t, v] = A_b * (p[b, t, v] - 1_{v == a_{b,t}})
    d_z = adv[:, None, None] * p
    d_z[b_idx, t_idx, train_actions] -= adv[:, None]

    # Exact analytical KL(pi_theta || pi_base) strictly on fresh on-policy rollouts
    log_p_f = log_p[:n_fresh]
    p_f = p[:n_fresh]
    diff_f = log_p_f - base_log_probs_fresh
    per_token_kl = np.sum(p_f * diff_f, axis=-1)
    seq_kl_exact = float(np.mean(np.sum(per_token_kl, axis=-1)))
    mean_per_token_kl = float(np.mean(per_token_kl))

    # Exact d(seq_kl_exact)/dz[b, t, v] = (1 / n_fresh) * p[b, t, v] * ((log_p - log_q) - kl_{b,t})
    d_z_kl = (p_f * (diff_f - per_token_kl[:, :, None])) / float(n_fresh)
    d_z[:n_fresh] += float(kl_coef) * d_z_kl

    total_loss = pg_loss + float(kl_coef) * seq_kl_exact
    d_raw_logits = d_z * inv_t

    # Monitoring metrics (Schulman k3 & policy entropy)
    base_tok_logp = base_log_probs_fresh[np.arange(n_fresh)[:, None], t_idx, train_actions[:n_fresh]]
    base_seq_logp = np.sum(base_tok_logp, axis=-1)
    log_ratio = np.clip(base_seq_logp - seq_logp[:n_fresh], -20.0, 20.0)
    kl_k3 = float(np.mean(np.exp(log_ratio) - 1.0 - log_ratio))
    policy_entropy = float(np.mean(-np.sum(p_f * log_p_f, axis=-1)))

    return total_loss, d_raw_logits, seq_kl_exact, mean_per_token_kl, kl_k3, policy_entropy


class TTTDiscoverSession:
    """Verifier-guided test-time discovery loop with ephemeral zero-mutation LoRA sidecars."""

    def __init__(
        self,
        model: CausalDiscoveryPolicy,
        verifier_reward_fn: VerifierRewardFn,
        *,
        problem_name: str = "discrete_discovery",
        config: Optional[TTTDiscoverConfig] = None,
        v100_config: Optional[V100TTTDiscoverConfig] = None,
    ) -> None:
        self.model = model
        self.verifier_reward_fn = verifier_reward_fn
        self.problem_name = str(problem_name)
        self.config = config if config is not None else TTTDiscoverConfig()
        first_param = next(model.parameters())
        base_dt_name = (
            _canonical_dtype_name(first_param.dtype)
            if first_param.dtype in (np.dtype(np.float16), np.dtype(np.float32))
            else "float32"
        )
        self.v100_config = (
            v100_config
            if v100_config is not None
            else V100TTTDiscoverConfig(
                rank=self.config.lora_rank,
                alpha=self.config.lora_alpha,
                base_dtype=base_dt_name,
                lora_master_dtype="float32",
            )
        )

    def run(self) -> TTTDiscoverRunResult:
        cfg = self.config
        if cfg.steps < 1:
            raise ValueError(f"steps must be >= 1, got {cfg.steps}")
        if cfg.batch_size < 2:
            raise ValueError(f"batch_size must be >= 2, got {cfg.batch_size}")

        t_start = time.perf_counter()
        rollout_rng = np.random.default_rng(int(cfg.seed))

        attachment = attach_ephemeral_lora(
            self.model,
            rank=cfg.lora_rank,
            alpha=cfg.lora_alpha,
            target_modules=cfg.target_modules,
            dropout=cfg.lora_dropout,
            init_std=cfg.lora_init_std,
            master_dtype=self.v100_config.np_lora_master_dtype,
            seed=cfg.seed,
            v100_config=self.v100_config,
        )

        archive = VerifiedArchive(max_entries=cfg.archive_size)
        step_history: List[StepTelemetry] = []
        adapted_module_names = sorted(attachment.wrapped_modules.keys())
        mid_run_sha = attachment.pre_attach_base_sha256
        detach_report: Optional[DetachVerificationReport] = None

        try:
            lora_params = attachment.lora_parameters()
            optimizer = AdamWOptimizer(
                lora_params,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )
            current_kl_coef = float(cfg.kl_coef)
            initial_best_reward = float("-inf")
            initial_mean_reward = 0.0

            for step in range(cfg.steps):
                # 1. Sample discrete candidate sequences from the LoRA-adapted policy.
                self.model.eval()
                actions = self.model.sample_sequences(
                    cfg.batch_size,
                    temperature=cfg.temperature,
                    rng=rollout_rng,
                )

                # 2. Deterministically verify every candidate with the ground-truth verifier.
                actions_list: List[CandidateSeq] = [tuple(int(tok) for tok in row) for row in actions.tolist()]
                reward_vals: List[float] = []
                for cand in actions_list:
                    r = float(self.verifier_reward_fn(cand))
                    if not math.isfinite(r):
                        raise ValueError(f"Verifier returned non-finite reward {r} for {cand}")
                    reward_vals.append(r)
                    archive.record(cand, r, step=step)

                rewards_np = np.asarray(reward_vals, dtype=np.float64)
                step_best = float(max(reward_vals))
                step_mean = float(sum(reward_vals) / len(reward_vals))
                if step == 0:
                    initial_best_reward = step_best
                    initial_mean_reward = step_mean

                n_fresh = int(actions.shape[0])
                train_actions = actions
                train_rewards = rewards_np
                if cfg.archive_replay_k > 0 and step > 0:
                    fresh_set = set(actions_list)
                    elites = [
                        e
                        for e in archive.top_k(cfg.archive_replay_k + n_fresh)
                        if e.candidate not in fresh_set
                    ][: cfg.archive_replay_k]
                    if elites:
                        elite_actions = np.asarray([list(e.candidate) for e in elites], dtype=np.int64)
                        elite_rewards = np.asarray([e.reward for e in elites], dtype=np.float64)
                        train_actions = np.concatenate([actions, elite_actions], axis=0)
                        train_rewards = np.concatenate([rewards_np, elite_rewards], axis=0)

                # 3. Compute TTT-Discover entropic weights & variance-reduced advantages.
                ent = compute_entropic_weights_and_advantages(
                    train_rewards,
                    beta=cfg.beta,
                    beta_mode=cfg.beta_mode,
                    target_entropic_kl=cfg.target_entropic_kl,
                    dtype=np.float64,
                )

                # 4. Evaluate exact frozen base policy log-probs by temporarily bypassing LoRA.
                with disable_ephemeral_lora(attachment):
                    base_logits = self.model.forward_logits(actions, record_cache=False) / float(cfg.temperature)
                    base_log_probs_all = _log_softmax(base_logits, axis=-1)

                # 5. Forward + exact analytical backward flowing ONLY into LoRA (A, B).
                self.model.train()
                optimizer.zero_grad()
                adapted_logits_raw = self.model.forward_logits(train_actions, record_cache=True)
                total_loss, d_raw_logits, seq_kl_val, per_tok_kl_val, kl_k3, policy_entropy = _compute_loss_and_dlogits(
                    adapted_logits_raw=adapted_logits_raw,
                    train_actions=train_actions,
                    advantages=ent.advantages,
                    base_log_probs_fresh=base_log_probs_all,
                    n_fresh=n_fresh,
                    kl_coef=current_kl_coef,
                    temperature=cfg.temperature,
                )
                self.model.backward_logits(d_raw_logits)
                if cfg.max_grad_norm > 0.0:
                    clip_grad_norm_(lora_params, max_norm=cfg.max_grad_norm)
                optimizer.step()

                if cfg.adaptive_kl:
                    if per_tok_kl_val > 1.2 * cfg.kl_target_per_token:
                        current_kl_coef = min(cfg.kl_coef_max, current_kl_coef * cfg.kl_adapt_up)
                    elif per_tok_kl_val < 0.6 * cfg.kl_target_per_token:
                        current_kl_coef = max(cfg.kl_coef_min, current_kl_coef * cfg.kl_adapt_down)

                if cfg.verify_base_every_n_steps > 0 and (
                    (step + 1) % cfg.verify_base_every_n_steps == 0 or step == cfg.steps - 1
                ):
                    mid_check = attachment.verify_base_immutable(raise_on_mutation=True)
                    mid_run_sha = mid_check.observed_sha256

                best_entry = archive.best
                assert best_entry is not None
                step_history.append(
                    StepTelemetry(
                        step=step,
                        step_best_reward=step_best,
                        step_mean_reward=step_mean,
                        archive_best_reward=best_entry.reward,
                        entropic_utility=ent.entropic_utility,
                        effective_beta=ent.effective_beta,
                        effective_sample_size=ent.effective_sample_size,
                        kl_seq_exact=seq_kl_val,
                        kl_per_token_exact=per_tok_kl_val,
                        kl_k3_estimate=kl_k3,
                        policy_entropy=policy_entropy,
                        kl_coef=current_kl_coef,
                        lora_delta_norm=attachment.total_adapter_delta_norm(),
                        loss=float(total_loss),
                    )
                )
        finally:
            detach_report = detach_ephemeral_lora(attachment, raise_on_mutation=True)

        assert detach_report is not None
        best_entry = archive.best
        assert best_entry is not None
        final_best_reward = float(best_entry.reward)
        final_step_mean_reward = float(step_history[-1].step_mean_reward)
        improvement_delta = final_best_reward - initial_best_reward
        if initial_best_reward > 1e-12:
            improvement_ratio = final_best_reward / initial_best_reward
        else:
            improvement_ratio = 1.0 + improvement_delta

        kl_per_tok_vals = [s.kl_per_token_exact for s in step_history]
        kl_seq_vals = [s.kl_seq_exact for s in step_history]
        elapsed_sec = time.perf_counter() - t_start

        receipt_payload: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "problem_name": self.problem_name,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_sec": round(elapsed_sec, 4),
            "seed": int(cfg.seed),
            "lora_rank": int(cfg.lora_rank),
            "lora_alpha": float(cfg.lora_alpha),
            "adapted_modules": adapted_module_names,
            "steps_executed": len(step_history),
            "batch_size": int(cfg.batch_size),
            "total_rollouts": int(len(step_history) * cfg.batch_size),
            "beta": float(cfg.beta),
            "beta_mode": cfg.beta_mode,
            "kl_coef_initial": float(cfg.kl_coef),
            "kl_coef_final": float(step_history[-1].kl_coef),
            "initial_best_reward": initial_best_reward,
            "initial_mean_reward": initial_mean_reward,
            "final_best_reward": final_best_reward,
            "final_step_mean_reward": final_step_mean_reward,
            "improvement_delta": improvement_delta,
            "improvement_ratio": improvement_ratio,
            "mean_reward_lift": final_step_mean_reward - initial_mean_reward,
            "best_candidate": list(best_entry.candidate),
            "best_candidate_sha256": best_entry.candidate_hash,
            "best_candidate_step": best_entry.step_discovered,
            "max_kl_per_token": float(max(kl_per_tok_vals)),
            "final_kl_per_token": float(kl_per_tok_vals[-1]),
            "mean_kl_per_token": float(sum(kl_per_tok_vals) / len(kl_per_tok_vals)),
            "max_kl_seq": float(max(kl_seq_vals)),
            "final_kl_seq": float(kl_seq_vals[-1]),
            "pre_attach_base_weight_sha256": detach_report.pre_attach_base_sha256,
            "mid_run_base_weight_sha256": mid_run_sha,
            "post_detach_base_weight_sha256": detach_report.post_detach_base_sha256,
            "base_weight_mutation": detach_report.base_weight_mutation,
            "base_weights_bit_identical": detach_report.base_weights_bit_identical,
            "lora_detached": (detach_report.remaining_lora_modules == 0),
            "v100_config": self.v100_config.to_dict(),
            "step_metrics": [s.to_dict() for s in step_history],
        }
        receipt = seal_discovery_receipt(receipt_payload)

        return TTTDiscoverRunResult(
            best_candidate=best_entry.candidate,
            best_reward=final_best_reward,
            initial_best_reward=initial_best_reward,
            initial_mean_reward=initial_mean_reward,
            final_step_mean_reward=final_step_mean_reward,
            improvement_ratio=improvement_ratio,
            archive=archive,
            step_history=step_history,
            detach_report=detach_report,
            receipt=receipt,
        )


def evaluate_frozen_base_baseline(
    model: CausalDiscoveryPolicy,
    verifier_reward_fn: VerifierRewardFn,
    *,
    total_rollouts: int,
    batch_size: int = 32,
    temperature: float = 1.0,
    seed: int = 20261219,
) -> Dict[str, Any]:
    """Evaluate equal-budget frozen-base random sampling without any LoRA adaptation."""
    rng = np.random.default_rng(int(seed))
    model.eval()

    rewards: List[float] = []
    best_cand: Optional[CandidateSeq] = None
    best_rew = float("-inf")
    remaining = int(total_rollouts)

    while remaining > 0:
        b = min(int(batch_size), remaining)
        seqs = model.sample_sequences(b, temperature=temperature, rng=rng)
        for row in seqs.tolist():
            cand = tuple(int(t) for t in row)
            r = float(verifier_reward_fn(cand))
            rewards.append(r)
            if r > best_rew:
                best_rew = r
                best_cand = cand
        remaining -= b

    return {
        "total_rollouts": len(rewards),
        "best_reward": best_rew,
        "mean_reward": float(sum(rewards) / max(1, len(rewards))),
        "best_candidate": list(best_cand) if best_cand is not None else [],
    }


def verify_lora_gradient_finite_difference(*, seed: int = 777, eps: float = 1e-5) -> Dict[str, Any]:
    """Verify exact analytical LoRA gradients against central finite differences on a mini policy."""
    policy = CausalDiscoveryPolicy(vocab_size=4, seq_len=5, d_model=8, n_heads=2, n_layers=1, seed=seed)
    attachment = attach_ephemeral_lora(policy, rank=2, alpha=4.0, init_std=0.25, seed=seed)
    try:
        # Non-zero B so both A and B have non-trivial gradients
        rng = np.random.default_rng(seed + 1)
        for mod in attachment.wrapped_modules.values():
            mod.lora_B.data = rng.normal(0.0, 0.2, size=mod.lora_B.shape).astype(np.float32)

        actions = np.asarray([[0, 1, 2, 3, 1], [3, 2, 1, 0, 2], [1, 1, 3, 2, 0]], dtype=np.int64)
        advantages = np.asarray([0.5, -0.2, -0.3], dtype=np.float64)
        with disable_ephemeral_lora(attachment):
            base_logp = _log_softmax(policy.forward_logits(actions, record_cache=False), axis=-1)

        def eval_loss() -> float:
            logits = policy.forward_logits(actions, record_cache=False)
            loss, *_ = _compute_loss_and_dlogits(logits, actions, advantages, base_logp, len(actions), 0.15, 1.0)
            return float(loss)

        # Analytical gradient
        for p in attachment.lora_parameters():
            p.grad = None
        logits = policy.forward_logits(actions, record_cache=True)
        _, d_logits, *_ = _compute_loss_and_dlogits(logits, actions, advantages, base_logp, len(actions), 0.15, 1.0)
        policy.backward_logits(d_logits)

        max_rel_err = 0.0
        checked = 0
        for p in attachment.lora_parameters():
            assert p.grad is not None
            flat_orig = p.data.astype(np.float64).reshape(-1)
            # Check up to 3 coordinates per LoRA matrix using float64 working copy
            p.data = p.data.astype(np.float64)
            coords = [0, flat_orig.size // 2, flat_orig.size - 1]
            for c_idx in sorted(set(coords)):
                an_g = float(p.grad.reshape(-1)[c_idx])
                orig = float(p.data.reshape(-1)[c_idx])
                p.data.reshape(-1)[c_idx] = orig + eps
                lp = eval_loss()
                p.data.reshape(-1)[c_idx] = orig - eps
                lm = eval_loss()
                p.data.reshape(-1)[c_idx] = orig
                num_g = (lp - lm) / (2.0 * eps)
                denom = max(1.0, abs(an_g), abs(num_g))
                rel = abs(an_g - num_g) / denom
                max_rel_err = max(max_rel_err, rel)
                checked += 1
        return {
            "passed": bool(max_rel_err < 1e-5),
            "max_relative_error": round(max_rel_err, 10),
            "coordinates_checked": checked,
        }
    finally:
        detach_ephemeral_lora(attachment, raise_on_mutation=True)


# ---------------------------------------------------------------------------
# 7. CLI Self-Demo & Unified ExoCore Dispatcher
# ---------------------------------------------------------------------------


def run_cli_demo(*, steps: int = 25, batch_size: int = 24, seed: int = 20261219) -> Dict[str, Any]:
    """Run an end-to-end self-contained demo: 4x V100 VRAM table + TTT-Discover vs frozen base."""
    v100 = V100TTTDiscoverConfig(
        compute_capability="sm_70",
        num_gpus=4,
        vram_per_gpu_gb=32.0,
        base_dtype="float16",
        lora_master_dtype="float32",
        autocast_dtype="float16",
        cuda_toolkit_major=12,
        rank=16,
        alpha=32.0,
    )
    vram_sweep = {
        str(r): est.to_dict()
        for r, est in v100.sweep_rank_vram_budgets(
            ranks=(4, 8, 16, 32),
            num_layers=40,
            hidden_size=5120,
            intermediate_size=13824,
            base_param_count=27_000_000_000,
            batch_size=4,
            seq_len=2048,
        ).items()
    }

    verifier = EpistaticCombinatorialVerifier(seq_len=16, vocab_size=6, seed=2026)
    policy = CausalDiscoveryPolicy(
        vocab_size=6, seq_len=16, d_model=32, n_heads=4, n_layers=2, seed=1214
    )
    cfg = TTTDiscoverConfig(
        steps=steps,
        batch_size=batch_size,
        lora_rank=8,
        lora_alpha=16.0,
        learning_rate=1.2e-2,
        beta=3.5,
        beta_mode="fixed",
        kl_coef=0.04,
        adaptive_kl=True,
        kl_target_per_token=0.75,
        seed=seed,
    )
    v100_cpu_guard = V100TTTDiscoverConfig(
        base_dtype="float32", lora_master_dtype="float32", autocast_dtype="float16", rank=8, alpha=16.0
    )

    baseline = evaluate_frozen_base_baseline(
        policy, verifier, total_rollouts=steps * batch_size, batch_size=batch_size, seed=seed
    )
    session = TTTDiscoverSession(
        policy,
        verifier,
        problem_name="epistatic_combinatorial_6x16",
        config=cfg,
        v100_config=v100_cpu_guard,
    )
    result = session.run()
    ok, errors = verify_discovery_receipt(result.receipt)
    q_size = max(1, len(result.step_history) // 4)
    quartile_means = [
        round(
            sum(s.step_mean_reward for s in result.step_history[i : i + q_size])
            / max(1, len(result.step_history[i : i + q_size])),
            4,
        )
        for i in range(0, len(result.step_history), q_size)
    ][:4]

    return {
        "v100_4x32gb_vram_sweep_27b_fp16": vram_sweep,
        "frozen_base_equal_budget": baseline,
        "ttt_discover_summary": {
            "problem_name": result.receipt["problem_name"],
            "initial_best_reward": result.initial_best_reward,
            "final_best_reward": result.best_reward,
            "improvement_ratio": result.improvement_ratio,
            "initial_mean_reward": result.initial_mean_reward,
            "final_step_mean_reward": result.final_step_mean_reward,
            "mean_reward_lift": result.final_step_mean_reward - result.initial_mean_reward,
            "quartile_mean_rewards": quartile_means,
            "max_possible_reward": verifier.max_possible_reward,
            "max_kl_per_token": result.receipt["max_kl_per_token"],
            "final_kl_per_token": result.receipt["final_kl_per_token"],
            "final_policy_entropy": result.step_history[-1].policy_entropy,
            "base_weights_bit_identical": result.receipt["base_weights_bit_identical"],
            "base_weight_mutation": result.receipt["base_weight_mutation"],
            "receipt_verified": ok,
            "receipt_errors": errors,
            "receipt_sha256": result.receipt["receipt_sha256"],
            "pre_attach_base_weight_sha256": result.receipt["pre_attach_base_weight_sha256"],
            "post_detach_base_weight_sha256": result.receipt["post_detach_base_weight_sha256"],
        },
    }


OPENAI_TOOL_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_ttt_discover_ephemeral_lora",
        "description": (
            "Pure-NumPy TTT-Discover ephemeral zero-base-mutation LoRA test-time adaptation engine "
            "with exponentially tilted entropic advantages, exact analytical KL anchor, Volta sm_70 "
            "VRAM budget estimator, and cryptographic SHA-256 base-weight immutability verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["discover", "vram_budget", "entropic_weights", "verify_gradients", "verify_receipt"],
                    "default": "discover",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def get_openai_tool_schema() -> Dict[str, Any]:
    return json.loads(json.dumps(OPENAI_TOOL_SCHEMA))


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def dispatch(action: Any = _EXOCORE_DISPATCH_UNSET, params: Any = _EXOCORE_DISPATCH_UNSET) -> Dict[str, Any]:
    """Unified ExoCore deterministic dispatcher for TTT-Discover ephemeral LoRA."""
    act = ""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, 'discover')
        if act == "discover":
            steps = max(2, min(int(p.get("steps", 12)), 80))
            batch_size = max(4, min(int(p.get("batch_size", 16)), 64))
            seed = int(p.get("seed", 20261219))
            problem = str(p.get("problem", "epistatic")).strip().lower()
            if problem == "labs":
                seq_len = max(6, min(int(p.get("seq_len", 11)), 24))
                policy = CausalDiscoveryPolicy(vocab_size=2, seq_len=seq_len, d_model=24, n_heads=4, n_layers=1, seed=seed)
                cfg = TTTDiscoverConfig(steps=steps, batch_size=batch_size, lora_rank=4, lora_alpha=8.0, seed=seed)
                v100_g = V100TTTDiscoverConfig(base_dtype="float32", lora_master_dtype="float32", autocast_dtype="float16", rank=4, alpha=8.0)
                res = TTTDiscoverSession(policy, labs_merit_factor_verifier, problem_name=f"labs_len{seq_len}", config=cfg, v100_config=v100_g).run()
                ok, errs = verify_discovery_receipt(res.receipt)
                out: Dict[str, Any] = {
                    "ok": bool(ok and res.detach_report.base_weights_bit_identical),
                    "engine": "ttt_discover_ephemeral_lora",
                    "action": act,
                    "problem": f"labs_len{seq_len}",
                    "initial_best_reward": res.initial_best_reward,
                    "final_best_reward": res.best_reward,
                    "improvement_ratio": res.improvement_ratio,
                    "base_weight_mutation": res.detach_report.base_weight_mutation,
                    "base_weights_bit_identical": res.detach_report.base_weights_bit_identical,
                    "receipt_verified": ok,
                    "receipt_errors": errs,
                    "receipt_sha256": res.receipt["receipt_sha256"],
                }
            else:
                demo = run_cli_demo(steps=steps, batch_size=batch_size, seed=seed)
                summary = demo["ttt_discover_summary"]
                out = {
                    "ok": bool(summary["receipt_verified"] and summary["base_weights_bit_identical"]),
                    "engine": "ttt_discover_ephemeral_lora",
                    "action": act,
                    "summary": summary,
                    "frozen_base_equal_budget": demo["frozen_base_equal_budget"],
                    "v100_4x32gb_vram_sweep_27b_fp16": demo["v100_4x32gb_vram_sweep_27b_fp16"],
                }
        elif act == "vram_budget":
            v100 = V100TTTDiscoverConfig(
                num_gpus=int(p.get("num_gpus", 4)),
                vram_per_gpu_gb=float(p.get("vram_per_gpu_gb", 32.0)),
                base_dtype=str(p.get("base_dtype", "float16")),
                lora_master_dtype=str(p.get("lora_master_dtype", "float32")),
                autocast_dtype=str(p.get("autocast_dtype", "float16")),
                rank=int(p.get("rank", 16)),
                alpha=float(p.get("alpha", 32.0)),
            )
            ranks = tuple(int(r) for r in p.get("ranks", (4, 8, 16, 32)))
            sweep = {
                str(r): est.to_dict()
                for r, est in v100.sweep_rank_vram_budgets(
                    ranks=ranks,
                    base_param_count=int(p.get("base_param_count", 27_000_000_000)),
                    batch_size=int(p.get("batch_size", 4)),
                    seq_len=int(p.get("seq_len", 2048)),
                ).items()
            }
            out = {"ok": True, "engine": "ttt_discover_ephemeral_lora", "action": act, "vram_sweep": sweep}
        elif act == "entropic_weights":
            rewards = [float(x) for x in p.get("rewards", [0.2, 0.5, 1.1, 2.4, 0.8])]
            ent = compute_entropic_weights_and_advantages(
                rewards,
                beta=float(p.get("beta", 4.0)),
                beta_mode=str(p.get("beta_mode", "fixed")),
                target_entropic_kl=float(p.get("target_entropic_kl", 0.6931471805599453)),
            )
            out = {
                "ok": True,
                "engine": "ttt_discover_ephemeral_lora",
                "action": act,
                "weights": [round(float(x), 8) for x in ent.weights.tolist()],
                "advantages": [round(float(x), 8) for x in ent.advantages.tolist()],
                "effective_beta": ent.effective_beta,
                "entropic_utility": ent.entropic_utility,
                "weight_kl_from_uniform": ent.weight_kl_from_uniform,
                "effective_sample_size": ent.effective_sample_size,
            }
        elif act == "verify_gradients":
            grad_chk = verify_lora_gradient_finite_difference(seed=int(p.get("seed", 777)))
            out = {"ok": bool(grad_chk["passed"]), "engine": "ttt_discover_ephemeral_lora", "action": act, **grad_chk}
        elif act == "verify_receipt":
            receipt = p.get("receipt", {})
            ok, errs = verify_discovery_receipt(dict(receipt) if isinstance(receipt, Mapping) else {})
            out = {"ok": ok, "engine": "ttt_discover_ephemeral_lora", "action": act, "verified": ok, "errors": errs}
        else:
            out = {"ok": False, "engine": "ttt_discover_ephemeral_lora", "error": f"Unknown action: {act!r}"}
        json.dumps(out, allow_nan=False)
        return out
    except Exception as exc:
        err = {"ok": False, "engine": "ttt_discover_ephemeral_lora", "action": act, "error": f"{type(exc).__name__}: {exc}"}
        json.dumps(err, allow_nan=False)
        return err


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="TTT-Discover Ephemeral Zero-Base-Mutation LoRA Test-Time Adapter Engine (Pure NumPy)"
    )
    parser.add_argument("--steps", type=int, default=25, help="Number of test-time RL steps")
    parser.add_argument("--batch-size", type=int, default=24, help="Rollouts per test-time step")
    parser.add_argument("--seed", type=int, default=20261219, help="Deterministic RNG seed")
    parser.add_argument("--json", action="store_true", help="Emit full machine-readable JSON output")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = parser.parse_args(argv)

    report = run_cli_demo(steps=args.steps, batch_size=args.batch_size, seed=args.seed)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    else:
        s = report["ttt_discover_summary"]
        b = report["frozen_base_equal_budget"]
        print("=" * 76)
        print("  TTT-Discover Ephemeral Zero-Base-Mutation LoRA Self-Demo (Pure NumPy)")
        print("=" * 76)
        print(f"Problem:               {s['problem_name']} (oracle max={s['max_possible_reward']:.3f})")
        print(f"Frozen Base (equal N): best={b['best_reward']:.4f} | mean={b['mean_reward']:.4f}")
        print(
            f"TTT-Discover LoRA:     initial_best={s['initial_best_reward']:.4f} -> "
            f"final_best={s['final_best_reward']:.4f} ({s['improvement_ratio']:.2f}x)"
        )
        print(
            f"Mean Reward Lift:      {s['initial_mean_reward']:.4f} -> "
            f"{s['final_step_mean_reward']:.4f} (+{s['mean_reward_lift']:.4f})"
        )
        print(
            f"KL Anchor (per-tok):   final={s['final_kl_per_token']:.4f} nats | "
            f"max={s['max_kl_per_token']:.4f} nats"
        )
        print(
            f"Base Weight Mutation:  {s['base_weight_mutation']} | "
            f"bit_identical={s['base_weights_bit_identical']}"
        )
        print(f"Receipt Verified:      {s['receipt_verified']} ({s['receipt_sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
