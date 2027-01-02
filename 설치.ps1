# 다른 컴퓨터에서 처음 한 번 실행한다.
#   powershell -ExecutionPolicy Bypass -File 설치.ps1 [-Files 손글씨_개인자료.zip]
param([string]$Files = '')
$ErrorActionPreference = 'Stop'
if ($Files) { $Files = (Resolve-Path -LiteralPath $Files).Path }
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
function Run([string]$exe, [string[]]$opts) {
    & $exe @opts
    if ($LASTEXITCODE -ne 0) { throw "실패($LASTEXITCODE): $exe $opts" }
}
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $venv)) {
    $base = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if (!(Test-Path -LiteralPath $base)) {
        $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike '*WindowsApps*') { $base = $cmd.Source }
        else { throw 'python.org에서 Python 3.12(64비트)를 설치한 뒤 다시 실행해 주세요.' }
    }
    Run $base @('-m', 'venv', '.venv')
}
$gpu = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
$build = if ($gpu) { 'cu126' } else { 'cpu' }
Run $venv @('-m', 'pip', 'install', '--timeout', '120', "torch==2.12.0+$build", "torchvision==0.27.0+$build", '--index-url', "https://download.pytorch.org/whl/$build")
Run $venv @('-m', 'pip', 'install', '-r', '코드\requirements-writer.txt')
if ($Files) {
    $action = if (Test-Path -LiteralPath $Files -PathType Container) { '복원' } else { '풀기' }
    Run $venv @('코드\개인자료.py', $action, $Files)
}
Run $venv @('코드\기본모델.py')
if ($Files) { Run $venv @('코드\개인자료.py', '점검') }
if (Test-Path -LiteralPath '.git') { git config core.hooksPath 코드/hooks }
if (!(Test-Path -LiteralPath '손글씨변환\설정.json')) {
    Copy-Item '손글씨변환\설정.견본.json' '손글씨변환\설정.json'
    Write-Host '손글씨변환\설정.json에 이름, 학번, 서버 정보를 적어 주세요.'
}
Write-Host '설치가 끝났습니다.'
