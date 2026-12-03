param(
    [string]$Model = "",
    [string]$Mmproj = "",
    [string]$LlamaServer = "",
    [int]$Port = 8800,
    [int]$Threads = 8,
    [int]$Context = 8192
)

$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $Model) {
    $Model = Join-Path $root ".tools\bimai\BiMai-HunyuanOCR-1.5-Caoshu-Q4_K_M.gguf"
}
if (-not $Mmproj) {
    $Mmproj = Join-Path $root ".tools\bimai\mmproj-hunyuan-base-f16.gguf"
}
if (-not $LlamaServer) {
    $cmd = Get-Command llama-server -ErrorAction SilentlyContinue
    if ($cmd) {
        $LlamaServer = $cmd.Source
    } else {
        $LlamaServer = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages\ggml.llamacpp_Microsoft.Winget.Source_8wekyb3d8bbwe\llama-server.exe"
    }
}
foreach ($p in @($Model, $Mmproj, $LlamaServer)) {
    if (-not (Test-Path $p)) { throw "not found: $p" }
}

Write-Host "llama-server: $LlamaServer"
Write-Host "model: $Model"
Write-Host "mmproj: $Mmproj"

& $LlamaServer -m $Model --mmproj $Mmproj --alias bimai `
    --host 127.0.0.1 --port $Port -c $Context -t $Threads
