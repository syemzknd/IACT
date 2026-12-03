param(
    [Parameter(Mandatory=$true)][string]$Url,
    [Parameter(Mandatory=$true)][string]$OutFile,
    [int]$Chunks = 8,
    [int64]$Size = 0
)

$ErrorActionPreference = "Stop"
$dir = Split-Path -Parent $OutFile
if (-not $dir) { $dir = "." }
New-Item -ItemType Directory -Force $dir | Out-Null

if ($Size -gt 0) {
    $length = $Size
} else {
    $headers = curl.exe -L -sI $Url
    $lenLine = $headers | Where-Object { $_ -match "^content-length:" } | Select-Object -Last 1
    if (-not $lenLine) {
        $lenLine = $headers | Where-Object { $_ -match "^x-linked-size:" } | Select-Object -Last 1
    }
    if (-not $lenLine) { throw "cannot get content-length" }
    $length = [int64](($lenLine -split ":")[1].Trim())
}
$chunk = [int64][math]::Ceiling($length / $Chunks)

Write-Host "size $([math]::Round($length/1MB,1)) MB, chunks $Chunks"

$jobs = @()
for ($i = 0; $i -lt $Chunks; $i++) {
    $a = $i * $chunk
    $b = [math]::Min($a + $chunk - 1, $length - 1)
    $part = "$OutFile.part$i"
    $jobs += Start-Job -ScriptBlock {
        param($u, $a, $b, $o)
        for ($try = 1; $try -le 3; $try++) {
            curl.exe -L -s --retry 2 -r "$a-$b" -o $o $u
            if ((Test-Path $o) -and ((Get-Item $o).Length -ge ($b - $a + 1))) { return }
            Start-Sleep -Seconds 2
        }
        throw "chunk failed $o"
    } -ArgumentList $Url, $a, $b, $part
}
$jobs | Wait-Job | Receive-Job
$jobs | Remove-Job

$fs = [System.IO.File]::Create($OutFile)
try {
    for ($i = 0; $i -lt $Chunks; $i++) {
        $part = "$OutFile.part$i"
        $bytes = [System.IO.File]::ReadAllBytes($part)
        $fs.Write($bytes, 0, $bytes.Length)
        Remove-Item $part -Force
    }
} finally {
    $fs.Close()
}

$got = (Get-Item $OutFile).Length
if ($got -ne $length) { throw "size mismatch: $got / $length" }
Write-Host "done $OutFile ($([math]::Round($got/1MB,1)) MB)"
