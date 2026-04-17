import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_prompt(tokenizer, user_input: str) -> str:
    messages = [
        {"role": "system", "content": "You are a concise and helpful assistant."},
        {"role": "user", "content": user_input},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_grad_enabled(False)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 1))

    model_id = os.environ.get("VLLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
    cache_dir = os.environ["HUGGINGFACE_HUB_CACHE"]
    max_new_tokens = int(os.environ.get("QWEN_MAX_NEW_TOKENS", "64"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"Loading model: {model_id}")
    print(f"Using cache: {cache_dir}")
    print(f"Device: {device}, dtype: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=True,
        cache_dir=cache_dir,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        local_files_only=True,
        cache_dir=cache_dir,
        dtype=dtype,
    )
    model.to(device)
    model.eval()

    # Explicitly enable KV cache at model and generation levels.
    model.config.use_cache = True
    model.generation_config.use_cache = True

    print("Ready. Type your question and press Enter.")
    print("Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye.")
            return 0

        prompt = build_prompt(tokenizer, user_input)
        start = time.perf_counter()

        with torch.inference_mode():
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                cache_implementation="dynamic",
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

        elapsed = time.perf_counter() - start
        output_ids = outputs[0][inputs["input_ids"].shape[-1] :]
        answer = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        print(f"Bot> {answer}")
        print(f"[{elapsed:.2f}s, max_new_tokens={max_new_tokens}]\n")


if __name__ == "__main__":
    raise SystemExit(main())
