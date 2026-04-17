"""
Linear KV Git (layer-2 only): base KV + incremental deltas + concat materialization.

Targets Hugging Face `AutoModelForCausalLM` with `DynamicCache` (Transformers 5.x + Qwen2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import torch
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicCache


LayerKV = tuple[torch.Tensor, torch.Tensor]
EnvelopeDeltas = list[list[LayerKV]]


def cache_seq_len(past: DynamicCache) -> int:
    if not past.layers:
        return 0
    layer0 = past.layers[0]
    if not layer0.is_initialized or layer0.keys is None:
        return 0
    return int(layer0.keys.shape[-2])


def layers_kv_clone(past: DynamicCache) -> list[LayerKV]:
    out: list[LayerKV] = []
    for layer in past.layers:
        if not layer.is_initialized or layer.keys is None or layer.values is None:
            raise ValueError("Cache layer is not initialized")
        out.append((layer.keys.clone(), layer.values.clone()))
    return out


def concat_layer_kvs(prefix: list[LayerKV], delta: list[LayerKV]) -> list[LayerKV]:
    if len(prefix) != len(delta):
        raise ValueError(f"Layer count mismatch: {len(prefix)} vs {len(delta)}")
    merged: list[LayerKV] = []
    for (k0, v0), (k1, v1) in zip(prefix, delta, strict=True):
        if k0.shape[:-2] != k1.shape[:-2]:
            raise ValueError(f"K batch/heads mismatch: {k0.shape} vs {k1.shape}")
        merged.append((torch.cat([k0, k1], dim=-2), torch.cat([v0, v1], dim=-2)))
    return merged


def dynamic_cache_from_layer_kvs(layer_kvs: Iterable[LayerKV]) -> DynamicCache:
    data = [(k, v) for k, v in layer_kvs]
    return DynamicCache(ddp_cache_data=data, config=None)


def clone_dynamic_cache(past: DynamicCache) -> DynamicCache:
    """
    Deep copy of KV tensors. Use this before incremental forwards if you must keep
    a stable KV0: `transformers` may grow the passed `past_key_values` in place.
    """
    return dynamic_cache_from_layer_kvs(layers_kv_clone(past))


def extract_delta_slices(full_after: DynamicCache, past_len: int, new_len: int) -> list[LayerKV]:
    if new_len <= 0:
        raise ValueError("new_len must be positive")
    end = past_len + new_len
    deltas: list[LayerKV] = []
    for layer in full_after.layers:
        if not layer.is_initialized or layer.keys is None or layer.values is None:
            raise ValueError("Cache layer is not initialized")
        if layer.keys.shape[-2] < end:
            raise ValueError(
                f"Cache seq {layer.keys.shape[-2]} shorter than slice end {end}"
            )
        deltas.append(
            (
                layer.keys[..., past_len:end, :].clone(),
                layer.values[..., past_len:end, :].clone(),
            )
        )
    return deltas


@dataclass
class LinearEnvelope:
    """KV0 plus per-segment Δ_i (each Δ_i is per-layer K/V for new tokens only)."""

    base: DynamicCache
    deltas: EnvelopeDeltas = field(default_factory=list)

    def materialize(self) -> DynamicCache:
        acc = layers_kv_clone(self.base)
        for d in self.deltas:
            acc = concat_layer_kvs(acc, d)
        return dynamic_cache_from_layer_kvs(acc)


def forward_cache(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    past_key_values: DynamicCache | None = None,
) -> Any:
    if attention_mask is None:
        if past_key_values is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)
        else:
            past_len = cache_seq_len(past_key_values)
            new_len = input_ids.shape[-1]
            attention_mask = torch.ones(
                input_ids.shape[0],
                past_len + new_len,
                device=input_ids.device,
                dtype=torch.long,
            )
    return model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
    )


def compute_base_kv(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
) -> DynamicCache:
    out = forward_cache(model, input_ids, past_key_values=None)
    if out.past_key_values is None:
        raise RuntimeError("Model returned no past_key_values (use_cache?)")
    return out.past_key_values


def compute_delta(
    model: PreTrainedModel,
    *,
    past_prefix: DynamicCache,
    new_token_ids: torch.Tensor,
) -> tuple[DynamicCache, list[LayerKV]]:
    """
    Δ = F_inc(new_tokens | KV_prefix). Returns (full cache after segment, Δ tensors per layer).

    Note: `past_prefix` is often updated in place to the full prefix; keep a
    `clone_dynamic_cache` snapshot if you still need the shorter prefix object.
    """
    past_len = cache_seq_len(past_prefix)
    new_len = int(new_token_ids.shape[-1])
    out = forward_cache(model, new_token_ids, past_key_values=past_prefix)
    if out.past_key_values is None:
        raise RuntimeError("Model returned no past_key_values")
    full = out.past_key_values
    delta = extract_delta_slices(full, past_len=past_len, new_len=new_len)
    return full, delta


def cache_max_abs_diff(a: DynamicCache, b: DynamicCache) -> tuple[float, float]:
    """Returns (max |K_a-K_b|, max |V_a-V_b|) over layers; shapes must match."""
    max_k = 0.0
    max_v = 0.0
    for la, lb in zip(a.layers, b.layers, strict=True):
        if la.keys is None or lb.keys is None or la.values is None or lb.values is None:
            raise ValueError("Uninitialized cache layer")
        max_k = max(max_k, float((la.keys - lb.keys).abs().max().item()))
        max_v = max(max_v, float((la.values - lb.values).abs().max().item()))
    return max_k, max_v


def caches_allclose(
    a: DynamicCache,
    b: DynamicCache,
    *,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> bool:
    if len(a.layers) != len(b.layers):
        return False
    for la, lb in zip(a.layers, b.layers, strict=True):
        if not la.is_initialized or not lb.is_initialized:
            return False
        if la.keys is None or lb.keys is None or la.values is None or lb.values is None:
            return False
        if la.keys.shape != lb.keys.shape or la.values.shape != lb.values.shape:
            return False
        if not torch.allclose(la.keys, lb.keys, rtol=rtol, atol=atol):
            return False
        if not torch.allclose(la.values, lb.values, rtol=rtol, atol=atol):
            return False
    return True
