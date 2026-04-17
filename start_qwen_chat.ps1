$ErrorActionPreference = "Stop"

# Keep all model/cache artifacts on E: only.
$env:HF_HOME = "E:\hf_cache\huggingface"
$env:HUGGINGFACE_HUB_CACHE = "E:\hf_cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = "E:\hf_cache\huggingface\hub"
$env:VLLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"
$env:QWEN_MAX_NEW_TOKENS = "64"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

$pythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Host "Missing .venv at E:\KV_Git\.venv"
    Write-Host "Please run: py -3.12 -m venv .venv"
    exit 1
}

& $pythonExe ".\qwen_chat.py"
exit $LASTEXITCODE
