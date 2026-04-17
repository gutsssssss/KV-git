"""
Verify linear KV Git on local Qwen cache: incremental Δ + concat vs one-shot forward.
"""

from __future__ import annotations

import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_git_linear import (
    LinearEnvelope,
    cache_max_abs_diff,
    caches_allclose,
    clone_dynamic_cache,
    compute_base_kv,
    compute_delta,
    concat_layer_kvs,
    dynamic_cache_from_layer_kvs,
    forward_cache,
    layers_kv_clone,
)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    cache_dir = os.environ.get(
        "HUGGINGFACE_HUB_CACHE", r"E:\hf_cache\huggingface\hub"
    )
    model_id = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"model={model_id} device={device} dtype={dtype}")
    print(f"cache_dir={cache_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, local_files_only=True, cache_dir=cache_dir
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        cache_dir=cache_dir,
        dtype=dtype,
    )
    model.to(device)
    model.eval()

    s0 = "You are a helpful assistant.\n"
    s1 = "User: What is 2+2?\n"
    s2 = "Assistant:"

    ids0 = tokenizer(s0, return_tensors="pt", add_special_tokens=True).input_ids.to(
        device
    )
    ids1 = tokenizer(s1, return_tensors="pt", add_special_tokens=False).input_ids.to(
        device
    )
    ids2 = tokenizer(s2, return_tensors="pt", add_special_tokens=False).input_ids.to(
        device
    )
    full_ids = torch.cat([ids0, ids1, ids2], dim=-1)
    one_shot = tokenizer(
        s0 + s1 + s2, return_tensors="pt", add_special_tokens=True
    ).input_ids.to(device)
    if not torch.equal(full_ids, one_shot):
        print("ERROR: token concat != one-shot tokenize; fix test strings.")
        return 1

    with torch.inference_mode():
        gold = forward_cache(model, full_ids).past_key_values
        if gold is None:
            print("ERROR: gold cache is None")
            return 1

        kv0 = compute_base_kv(model, ids0)
        kv0_snapshot = clone_dynamic_cache(kv0)
        full1, d1 = compute_delta(model, past_prefix=kv0, new_token_ids=ids1)
        _, d2 = compute_delta(model, past_prefix=full1, new_token_ids=ids2)

        env = LinearEnvelope(base=kv0_snapshot, deltas=[d1, d2])
        materialized = env.materialize()

    # fp16 one-shot vs incremental can differ slightly (different accumulation order).
    rtol, atol = 0.1, 0.1
    ok = caches_allclose(materialized, gold, rtol=rtol, atol=atol)
    print(f"materialized vs gold allclose (rtol={rtol}, atol={atol}): {ok}")
    if not ok:
        mk, mv = cache_max_abs_diff(materialized, gold)
        print(f"FAIL: envelope mismatch; max abs diff K={mk}, V={mv}")
        return 1

    # Order violation: KV0 plus delta_2 only (skip delta_1) should not match gold.
    bad = dynamic_cache_from_layer_kvs(
        concat_layer_kvs(layers_kv_clone(kv0_snapshot), d2)
    )
    bad_ok = caches_allclose(bad, gold, rtol=rtol, atol=atol)
    print(f"skip-delta1 concat matches gold (should be False): {bad_ok}")
    if bad_ok:
        print("WARN: skipped-delta check unexpectedly passed; tokenization may alias")

    print("OK: linear KV Git verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
