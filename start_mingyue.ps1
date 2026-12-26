<#
.SYNOPSIS
Unified Mingyue (明月) launcher: verifies GGUF SHA-256, starts llama-server.exe as a
managed child process, waits for /health, runs FastAPI on 127.0.0.1:8000, and cleanly
stops llama-server.exe + checkpoints SQLite WAL on exit.
#>
param(
    [string]$ModelPath = "",
    [string]$DbPath = "",
    [string]$ExpectedSha256 = "",
    [int]$ServerPort = 8081,
    [int]$ApiPort = 8000,
    [int]$CtxSize = 3072,
    [int]$Threads = 4,
    [string]$FlashAttn = "on",
    [string]$CacheTypeK = "q8_0",
    [string]$CacheTypeV = "q8_0",
    [switch]$SkipChecksum
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$DataDir = Join-Path $ScriptDir "data"
New-Item -ItemType Directory -Force -Path $DataDir | Out-Null

# Precedence: CLI param > MINGYUE_* env var > data/mingyue.local.json > built-in default
$LocalCfg = $null
$LocalCfgPath = Join-Path $DataDir "mingyue.local.json"
if (Test-Path $LocalCfgPath) {
    try {
        $LocalCfg = Get-Content -Path $LocalCfgPath -Raw | ConvertFrom-Json
    } catch {
        Write-Warning "[mingyue] Ignoring invalid JSON in $LocalCfgPath"
    }
}

if (-not $ModelPath) {
    if ($env:MINGYUE_LLM_GGUF_PATH) {
        $ModelPath = $env:MINGYUE_LLM_GGUF_PATH
    } elseif ($LocalCfg -and $LocalCfg.gguf_model_path) {
        $ModelPath = [string]$LocalCfg.gguf_model_path
    } else {
        $ModelPath = "C:\Users\Acer\Desktop\Quant-LAB\models\qwen-1.5b-Q4_K_M.gguf"
    }
}

if (-not $ExpectedSha256) {
    if ($env:MINGYUE_LLM_GGUF_SHA256) {
        $ExpectedSha256 = $env:MINGYUE_LLM_GGUF_SHA256
    } elseif ($LocalCfg -and $LocalCfg.gguf_sha256) {
        $ExpectedSha256 = [string]$LocalCfg.gguf_sha256
    } elseif ([System.IO.Path]::GetFileName($ModelPath) -eq "qwen-1.5b-Q4_K_M.gguf") {
        $ExpectedSha256 = "E0388A02D822C6CEDA089B6F941894F69E906F2752A577598B301F47B72FDE46"
    }
}

if (-not $DbPath) {
    if ($env:MINGYUE_DB_PATH) {
        $DbPath = $env:MINGYUE_DB_PATH
    } elseif ($LocalCfg -and $LocalCfg.db_path) {
        $DbPath = [string]$LocalCfg.db_path
    } else {
        $DbPath = Join-Path $DataDir "mingyue.db"
    }
}
$DbPath = [System.IO.Path]::GetFullPath($DbPath)

if (-not $PSBoundParameters.ContainsKey("CtxSize") -and $env:MINGYUE_N_CTX) {
    $CtxSize = [int]$env:MINGYUE_N_CTX
} elseif (-not $PSBoundParameters.ContainsKey("CtxSize") -and $LocalCfg -and $LocalCfg.n_ctx) {
    $CtxSize = [int]$LocalCfg.n_ctx
}

$llamaServer = (Get-Command llama-server -ErrorAction SilentlyContinue).Source
if (-not $llamaServer) {
    $fallback = "C:\Users\Acer\AppData\Local\Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
    if (Test-Path $fallback) {
        $llamaServer = $fallback
    } else {
        throw "llama-server.exe not found in PATH or WinGet packages."
    }
}

if (-not (Test-Path $ModelPath)) {
    throw "GGUF model not found: $ModelPath"
}

if (-not $SkipChecksum -and $ExpectedSha256) {
    $actual = (Get-FileHash -Path $ModelPath -Algorithm SHA256).Hash
    if ($actual -ne $ExpectedSha256.ToUpperInvariant()) {
        throw "GGUF SHA-256 mismatch! Expected $ExpectedSha256, got $actual."
    }
    Write-Host "[mingyue] Verified GGUF SHA-256 checksum."
}

$LogOut = Join-Path $DataDir "llama_server.out.log"
$LogErr = Join-Path $DataDir "llama_server.err.log"

$llamaArgs = @(
    "-m", "`"$ModelPath`"",
    "--host", "127.0.0.1",
    "--port", "$ServerPort",
    "-c", "$CtxSize",
    "-t", "$Threads",
    "-ngl", "0",
    "-np", "1",
    "-fa", $FlashAttn,
    "-ctk", $CacheTypeK,
    "-ctv", $CacheTypeV,
    "--offline",
    "--no-webui",
    "--cache-prompt"
)

$llamaProc = $null
try {
    Write-Host "[mingyue] Launching managed llama-server (ctx=$CtxSize, fa=$FlashAttn, kv=$CacheTypeK/$CacheTypeV) on 127.0.0.1:$ServerPort..."
    $llamaProc = Start-Process -FilePath $llamaServer `
        -ArgumentList ($llamaArgs -join " ") `
        -NoNewWindow -PassThru `
        -RedirectStandardOutput $LogOut `
        -RedirectStandardError $LogErr

    $ready = $false
    for ($i = 0; $i -lt 45; $i++) {
        if ($llamaProc.HasExited) {
            throw "llama-server exited early (code $($llamaProc.ExitCode)). Check $LogErr"
        }
        try {
            $h = Invoke-RestMethod -Uri "http://127.0.0.1:$ServerPort/health" -TimeoutSec 2
            if ($h.status -eq "ok") {
                $ready = $true
                break
            }
        } catch {
            # still loading
        }
        Start-Sleep -Seconds 1
    }
    if (-not $ready) {
        throw "Timed out waiting for llama-server on http://127.0.0.1:$ServerPort/health"
    }
    Write-Host "[mingyue] llama-server ready (PID $($llamaProc.Id)). Starting FastAPI on http://127.0.0.1:$ApiPort ..."

    $env:MINGYUE_INFERENCE_BACKEND = "llama_server"
    $env:MINGYUE_LLAMA_SERVER_URL = "http://127.0.0.1:$ServerPort"
    $env:MINGYUE_LLM_GGUF_PATH = $ModelPath
    if ($ExpectedSha256) {
        $env:MINGYUE_LLM_GGUF_SHA256 = $ExpectedSha256
    }
    $env:MINGYUE_DB_PATH = $DbPath
    $env:MINGYUE_N_CTX = "$CtxSize"
    $env:MINGYUE_PORT = "$ApiPort"
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    $env:OLLAMA_NO_CLOUD = "1"

    python main.py
} finally {
    $ErrorActionPreference = "Continue"
    $tokenPath = Join-Path $DataDir ".session_token"
    if (Test-Path $tokenPath) {
        Remove-Item -Path $tokenPath -Force -ErrorAction SilentlyContinue
        Write-Host "[mingyue] Removed ephemeral .session_token."
    }
    if ($null -ne $llamaProc -and -not $llamaProc.HasExited) {
        Write-Host "[mingyue] Stopping managed llama-server (PID $($llamaProc.Id))..."
        Stop-Process -Id $llamaProc.Id -Force -ErrorAction SilentlyContinue
        $llamaProc.WaitForExit(5000) | Out-Null
    }
    if (Test-Path $DbPath) {
        Write-Host "[mingyue] Checkpointing SQLite WAL ($DbPath)..."
        python -c "import sqlite3; c=sqlite3.connect(r'$DbPath'); res=c.execute('PRAGMA wal_checkpoint(TRUNCATE);').fetchone(); c.close(); print('[mingyue] WAL checkpoint complete:', res)"
    }
}
