#Requires -Version 5.1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$env:MINIMAX_H3_ROOT = $Root
$env:MINIMAX_TARGET_VRAM_GB = $(if ($env:MINIMAX_TARGET_VRAM_GB) { $env:MINIMAX_TARGET_VRAM_GB } else { "24" })
$env:MINIMAX_TARGET_RAM_GB = $(if ($env:MINIMAX_TARGET_RAM_GB) { $env:MINIMAX_TARGET_RAM_GB } else { "64" })
$env:HF_HOME = Join-Path $Root "data\hf-cache"
$env:PORT = $(if ($env:PORT) { $env:PORT } else { "7860" })

Write-Host "=== このマシンの実測 ==="
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
  nvidia-smi -L
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} else {
  Write-Host "nvidia-smi が見つかりません。NVIDIA ドライバを入れてから再実行してください。"
}

python -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel setuptools

$hasCuda = $false
try {
  python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
  if ($LASTEXITCODE -eq 0) { $hasCuda = $true }
} catch { $hasCuda = $false }

if (-not $hasCuda) {
  if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "Installing CUDA PyTorch (cu128, fallback cu124)..."
    python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu128
    if ($LASTEXITCODE -ne 0) {
      python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu124
    }
  } else {
    python -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
  }
}

python -m pip install -r requirements.txt
python -m pip install --upgrade "git+https://github.com/huggingface/diffusers.git"
New-Item -ItemType Directory -Force -Path data\outputs, data\uploads, data\hf-cache, data\models, logs | Out-Null
python -m app.hardware

$env:PYTHONUNBUFFERED = "1"
Start-Process -NoNewWindow -FilePath "python" -ArgumentList "-m","uvicorn","app.main:app","--host","0.0.0.0","--port",$env:PORT
python scripts\load_h3.py
Write-Host "MiniMax H3 Studio: http://127.0.0.1:$($env:PORT)"
Start-Process "http://127.0.0.1:$($env:PORT)"
