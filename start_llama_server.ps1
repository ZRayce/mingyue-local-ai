<#
.SYNOPSIS
Starts Mingyue's local llama.cpp server bound strictly to 127.0.0.1:8081 in offline mode
with Flash Attention and Q8_0 KV cache quantization for 8GB RAM systems.
#>
param(
    [string]$ModelPath = "C:\Users\Acer\Desktop\Quant-LAB\models\qwen-1.5b-Q4_K_M.gguf",
    [string]$ExpectedSha256 = "E0388A02D822C6CEDA089B6F941894F69E906F2752A577598B301F47B72FDE46",
    [int]$Port = 8081,
    [int]$CtxSize = 3072,
    [int]$Threads = 4,
    [string]$FlashAttn = "on",
    [string]$CacheTypeK = "q8_0",
    [string]$CacheTypeV = "q8_0",
    [switch]$SkipChecksum
)

$ErrorActionPreference = "Stop"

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
        throw "GGUF SHA-256 mismatch for $ModelPath! Expected $ExpectedSha256, got $actual."
    }
    Write-Host "Verified GGUF SHA-256 checksum."
}

$argsList = @(
    "-m", $ModelPath,
    "--host", "127.0.0.1",
    "--port", "$Port",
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

Write-Host "Starting llama-server offline on http://127.0.0.1:$Port (ctx=$CtxSize, threads=$Threads, fa=$FlashAttn, kv=$CacheTypeK/$CacheTypeV)..."
& $llamaServer @argsList
