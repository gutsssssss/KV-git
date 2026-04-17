$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Force all caches/temp to E: only.
$env:HF_HOME = "E:\hf_cache\huggingface"
$env:HUGGINGFACE_HUB_CACHE = "E:\hf_cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = "E:\hf_cache\huggingface\hub"
$env:TORCH_HOME = "E:\hf_cache\torch"
$env:XDG_CACHE_HOME = "E:\hf_cache"
$env:PIP_CACHE_DIR = "E:\hf_cache\pip"
$env:TEMP = "E:\temp"
$env:TMP = "E:\temp"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:STREAMLIT_BROWSER_GATHER_USAGE_STATS = "false"
$env:STREAMLIT_SERVER_FILE_WATCHER_TYPE = "none"
# Reduces fragmentation OOM on some drivers (optional):
# $env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

# Ensure target directories exist.
$dirs = @(
    "E:\hf_cache",
    "E:\hf_cache\huggingface",
    "E:\hf_cache\huggingface\hub",
    "E:\hf_cache\torch",
    "E:\hf_cache\pip",
    "E:\temp"
)
foreach ($d in $dirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Path $d | Out-Null
    }
}

$pythonExe = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    Write-Host "Missing .venv at E:\KV_Git\.venv"
    Write-Host "Please run: py -3.12 -m venv .venv"
    exit 1
}

& $pythonExe -m streamlit run ".\app_kv_tree.py" --server.showEmailPrompt false
