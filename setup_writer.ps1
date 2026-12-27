# Set up document writing on another PC (NVIDIA GPU or CPU only).
#   powershell -ExecutionPolicy Bypass -File setup_writer.ps1 -Files C:\Users\me\Downloads
# -Files: folder holding disa_base.zip and disa_personal.zip
param([string]$Files = "$env:USERPROFILE\Downloads", [switch]$Cpu)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Run([string]$exe, [string[]]$opts) {
    & $exe @opts
    if ($LASTEXITCODE -ne 0) { throw "Exit $LASTEXITCODE running $exe $opts" }
}
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $venv)) {
    $base = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if (!(Test-Path -LiteralPath $base)) {
        $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike '*WindowsApps*') { $base = $cmd.Source }
        else { throw 'Install Python 3.12 (64-bit) from python.org, then run this again.' }
    }
    Run $base @('-c', 'import sys;sys.exit(0 if (3,11)<=sys.version_info[:2]<=(3,13) else 1)')
    Run $base @('-m', 'venv', '.venv')
}
Run $venv @('pack.py', 'unpack', $Files)
$gpu = !$Cpu -and (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)
$build = if ($gpu) { 'cu126' } else { 'cpu' }
Write-Host "Installing the $build build of PyTorch"
Run $venv @('-m', 'pip', 'install', '--timeout', '120', '--retries', '5', "torch==2.12.0+$build", "torchvision==0.27.0+$build", '--index-url', "https://download.pytorch.org/whl/$build")
Run $venv @('-m', 'pip', 'install', '-r', 'requirements-writer.txt')
Run $venv @('write_doc.py', 'check')
Write-Host 'PASS - give a homework PDF to Claude Code in this folder and ask to complete it.'
