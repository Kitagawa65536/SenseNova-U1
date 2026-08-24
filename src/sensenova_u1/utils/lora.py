from __future__ import annotations

import logging

import torch
import torch.nn.functional as F
from safetensors.torch import safe_open
from torch import nn


LOGGER = logging.getLogger(__name__)
_LORA_DOWN_SUFFIX = ".lora_down.weight"
_LORA_UP_SUFFIX = ".lora_up.weight"
_LORA_ALPHA_SUFFIX = ".alpha"
_COMFYUI_PREFIX = "diffusion_model."


class DynamicLoRALinear(nn.Module):
    """Add an inference-only LoRA residual without modifying the base weight.

    Quantized linear layers cannot accept the usual ``weight += B @ A`` merge:
    their Parameter stores packed bytes rather than the logical dense matrix.
    This wrapper preserves the original module and evaluates the mathematically
    equivalent residual ``base(x) + scale * B(A(x))`` at runtime.

    Keeping the LoRA tensors as registered Parameters makes the adapter work
    with the project's layer-offload path: they are pinned, prefetched, and
    evicted together with the decoder layer containing the wrapped module.
    """

    def __init__(
        self,
        base_layer: nn.Module,
        lora_down: torch.Tensor,
        lora_up: torch.Tensor,
        *,
        alpha: float,
    ) -> None:
        super().__init__()
        if lora_down.ndim != 2 or lora_up.ndim != 2:
            raise ValueError("LoRA up/down tensors must both be matrices.")
        rank, in_features = lora_down.shape
        out_features, up_rank = lora_up.shape
        if rank != up_rank:
            raise ValueError(f"LoRA rank mismatch: down={rank}, up={up_rank}.")
        if rank == 0:
            raise ValueError("LoRA rank must be greater than zero.")

        base_in_features = getattr(base_layer, "in_features", None)
        base_out_features = getattr(base_layer, "out_features", None)
        if base_in_features != in_features or base_out_features != out_features:
            raise ValueError(
                "LoRA/base shape mismatch: "
                f"base=({base_out_features}, {base_in_features}), "
                f"lora=({out_features}, {in_features})."
            )

        weight = getattr(base_layer, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise TypeError(f"LoRA target {type(base_layer).__name__} has no tensor weight.")

        self.base_layer = base_layer
        # Follow the base layer's initial placement. LayerOffloadWrapper will
        # subsequently move these registered tensors with their parent layer.
        target_device = weight.device
        self.lora_down = nn.Parameter(lora_down.to(device=target_device), requires_grad=False)
        self.lora_up = nn.Parameter(lora_up.to(device=target_device), requires_grad=False)
        self.scaling = float(alpha) / rank
        self.in_features = int(in_features)
        self.out_features = int(out_features)

    @property
    def weight(self) -> torch.Tensor:
        """Expose the base weight for code that treats this as a Linear module."""
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return getattr(self.base_layer, "bias", None)

    @property
    def compute_dtype(self) -> torch.dtype:
        return getattr(self.base_layer, "compute_dtype", None) or self.lora_down.dtype

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base_layer(inputs)
        lora_input = inputs.to(dtype=self.lora_down.dtype)
        residual = F.linear(F.linear(lora_input, self.lora_down), self.lora_up)
        return base_output + residual.to(dtype=base_output.dtype).mul(self.scaling)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.lora_down.shape[0]}, scaling={self.scaling:g}, "
            f"base={type(self.base_layer).__name__}"
        )


def build_lora_names(key, lora_down_key, lora_up_key, is_native_weight):
    base = _COMFYUI_PREFIX if is_native_weight else ""
    lora_down = base + key.replace(".weight", lora_down_key)
    lora_up = base + key.replace(".weight", lora_up_key)
    lora_alpha = base + key.replace(".weight", _LORA_ALPHA_SUFFIX)
    return lora_down, lora_up, lora_alpha


def _uses_gguf_linear(model: nn.Module) -> bool:
    """Detect Diffusers GGUF modules without making GGUF a core dependency."""
    return any(type(module).__name__ == "GGUFLinear" for module in model.modules())


def _strip_lora_target(key: str, suffix: str, is_native_weight: bool) -> str:
    if is_native_weight:
        if not key.startswith(_COMFYUI_PREFIX):
            raise ValueError(f"Expected ComfyUI LoRA key to start with {_COMFYUI_PREFIX!r}: {key}")
        key = key[len(_COMFYUI_PREFIX) :]
    if not key.endswith(suffix):
        raise ValueError(f"LoRA key does not end with {suffix!r}: {key}")
    return key[: -len(suffix)]


def _replace_submodule(model: nn.Module, path: str, replacement: nn.Module) -> None:
    parent_path, separator, child_name = path.rpartition(".")
    parent = model.get_submodule(parent_path) if separator else model
    if child_name not in parent._modules:
        raise KeyError(f"LoRA target is not a registered submodule: {path}")
    parent._modules[child_name] = replacement


def apply_dynamic_lora_weight(
    model: nn.Module,
    lora_state_dict: dict[str, torch.Tensor],
    lora_down_key: str = _LORA_DOWN_SUFFIX,
    lora_up_key: str = _LORA_UP_SUFFIX,
) -> nn.Module:
    """Attach runtime LoRA adapters to a model containing packed GGUF weights."""
    is_native_weight = any(key.startswith(_COMFYUI_PREFIX) for key in lora_state_dict)
    down_keys = sorted(key for key in lora_state_dict if key.endswith(lora_down_key))
    if not down_keys:
        raise ValueError(f"No LoRA tensors ending with {lora_down_key!r} were found.")

    replacements: list[tuple[str, DynamicLoRALinear]] = []
    for down_name in down_keys:
        target_path = _strip_lora_target(down_name, lora_down_key, is_native_weight)
        prefix = _COMFYUI_PREFIX if is_native_weight else ""
        up_name = f"{prefix}{target_path}{lora_up_key}"
        alpha_name = f"{prefix}{target_path}{_LORA_ALPHA_SUFFIX}"
        if up_name not in lora_state_dict:
            raise KeyError(f"Missing LoRA up tensor for {target_path}: {up_name}")
        if alpha_name not in lora_state_dict:
            raise KeyError(f"Missing LoRA alpha tensor for {target_path}: {alpha_name}")

        base_layer = model.get_submodule(target_path)
        if isinstance(base_layer, DynamicLoRALinear):
            raise RuntimeError(f"LoRA target already has a dynamic adapter: {target_path}")
        adapter = DynamicLoRALinear(
            base_layer,
            lora_state_dict[down_name],
            lora_state_dict[up_name],
            alpha=float(lora_state_dict[alpha_name]),
        )
        replacements.append((target_path, adapter))

    # Validate every target before mutating the module tree. A malformed LoRA
    # must never leave a model with only a prefix of its adapters installed.
    for target_path, adapter in replacements:
        _replace_submodule(model, target_path, adapter)

    LOGGER.info("Attached %d dynamic LoRA adapters to GGUF model.", len(replacements))
    return model


def load_and_merge_lora_weight(
    model: nn.Module,
    lora_state_dict: dict,
    lora_down_key: str = _LORA_DOWN_SUFFIX,
    lora_up_key: str = _LORA_UP_SUFFIX,
):
    """Apply LoRA, dynamically for GGUF and by merging for dense checkpoints."""
    if _uses_gguf_linear(model):
        return apply_dynamic_lora_weight(model, lora_state_dict, lora_down_key, lora_up_key)

    is_native_weight = any(_COMFYUI_PREFIX in key for key in lora_state_dict)
    for key, value in model.named_parameters():
        lora_down_name, lora_up_name, lora_alpha_name = build_lora_names(
            key, lora_down_key, lora_up_key, is_native_weight
        )
        if lora_down_name in lora_state_dict:
            lora_down = lora_state_dict[lora_down_name].to(dtype=torch.float32)
            lora_up = lora_state_dict[lora_up_name].to(dtype=torch.float32)
            lora_alpha = float(lora_state_dict[lora_alpha_name])
            rank = lora_down.shape[0]
            scaling_factor = lora_alpha / rank
            assert lora_up.dtype == torch.float32
            assert lora_down.dtype == torch.float32
            delta_W = scaling_factor * torch.matmul(lora_up, lora_down).to(value.device)
            value.data = (value.data + delta_W).type_as(value.data)
    return model


def load_and_merge_lora_weight_from_safetensors(
    model: nn.Module,
    lora_weight_path: str,
    lora_down_key: str = _LORA_DOWN_SUFFIX,
    lora_up_key: str = _LORA_UP_SUFFIX,
):
    lora_state_dict = {}
    with safe_open(lora_weight_path, framework="pt", device="cpu") as f:
        for key in f.keys():
            lora_state_dict[key] = f.get_tensor(key)
    model = load_and_merge_lora_weight(model, lora_state_dict, lora_down_key, lora_up_key)
    return model
