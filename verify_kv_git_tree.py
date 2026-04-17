"""
Verify Tree KV Git: shared prefix, two branches, each vs one-shot gold; cross-branch must differ.
"""

from __future__ import annotations

import os
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_git_linear import cache_max_abs_diff, caches_allclose, forward_cache
from kv_git_tree import TreeKVGit


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")

    cache_dir = os.environ.get(
        "HUGGINGFACE_HUB_CACHE", r"E:\hf_cache\huggingface\hub"
    )
    model_id = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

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
    s1 = "User: Pick a short answer style.\n"
    s2a = "Assistant: Answer A - one line.\n"
    s2b = "Assistant: Answer B - different line.\n"

    def token_ids_for_full(prefix: str) -> torch.Tensor:
        return tokenizer(
            prefix, return_tensors="pt", add_special_tokens=True
        ).input_ids.to(device)

    ids0 = tokenizer(s0, return_tensors="pt", add_special_tokens=True).input_ids.to(
        device
    )
    ids1 = tokenizer(s1, return_tensors="pt", add_special_tokens=False).input_ids.to(
        device
    )
    ids2a = tokenizer(s2a, return_tensors="pt", add_special_tokens=False).input_ids.to(
        device
    )
    ids2b = tokenizer(s2b, return_tensors="pt", add_special_tokens=False).input_ids.to(
        device
    )

    cat_a = torch.cat([ids0, ids1, ids2a], dim=-1)
    cat_b = torch.cat([ids0, ids1, ids2b], dim=-1)
    if not torch.equal(cat_a, token_ids_for_full(s0 + s1 + s2a)):
        print("ERROR: token concat A != one-shot")
        return 1
    if not torch.equal(cat_b, token_ids_for_full(s0 + s1 + s2b)):
        print("ERROR: token concat B != one-shot")
        return 1

    rtol, atol = 0.1, 0.1

    with torch.inference_mode():
        gold_a = forward_cache(model, cat_a).past_key_values
        gold_b = forward_cache(model, cat_b).past_key_values
        if gold_a is None or gold_b is None:
            print("ERROR: gold cache is None")
            return 1

        tree = TreeKVGit.from_prompt(model, tokenizer, device, s0, label="root")
        n1 = tree.append(0, s1, add_special_tokens=False, label="shared")
        leaf_a = tree.append(n1, s2a, add_special_tokens=False, label="branch_a")
        leaf_b = tree.append(n1, s2b, add_special_tokens=False, label="branch_b")

        mat_a = tree.materialize(leaf_a)
        mat_b = tree.materialize(leaf_b)

    ok_a = caches_allclose(mat_a, gold_a, rtol=rtol, atol=atol)
    ok_b = caches_allclose(mat_b, gold_b, rtol=rtol, atol=atol)
    print(f"branch A materialized vs gold allclose: {ok_a}")
    print(f"branch B materialized vs gold allclose: {ok_b}")
    if not ok_a or not ok_b:
        if not ok_a:
            mk, mv = cache_max_abs_diff(mat_a, gold_a)
            print(f"FAIL A: max abs diff K={mk}, V={mv}")
        if not ok_b:
            mk, mv = cache_max_abs_diff(mat_b, gold_b)
            print(f"FAIL B: max abs diff K={mk}, V={mv}")
        return 1

    cross_ab = caches_allclose(mat_a, gold_b, rtol=rtol, atol=atol)
    cross_ba = caches_allclose(mat_b, gold_a, rtol=rtol, atol=atol)
    print(f"cross A vs gold_B (should be False): {cross_ab}")
    print(f"cross B vs gold_A (should be False): {cross_ba}")
    if cross_ab or cross_ba:
        print("FAIL: cross-branch matched under loose tolerance")
        return 1

    print("OK: Tree KV Git verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
