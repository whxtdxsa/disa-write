$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$ProgressPreference = 'SilentlyContinue'
function Run-Checked([string]$exe,[string[]]$opts) {
    & $exe @opts
    if ($LASTEXITCODE -ne 0) { throw "Exit $LASTEXITCODE running $exe $opts" }
}
$venv = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $venv)) {
    $base = $null
    $local = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    $candidates = @($local)
    if (Get-Command py.exe -ErrorAction SilentlyContinue) {
        try { $found = & py.exe -3.12 -c 'import sys;print(sys.executable)' 2>$null } catch { $found=$null }
        if ($found) { $candidates += $found }
    }
    $cmd = Get-Command python.exe -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike '*WindowsApps*') { $candidates += $cmd.Source }
    foreach ($file in $candidates) {
        if (Test-Path -LiteralPath $file) {
            & $file -c 'import sys;sys.exit(0 if sys.version_info[:2] in [(3,11),(3,12),(3,13)] and sys.maxsize>2**32 else 1)'
            if ($LASTEXITCODE -eq 0) { $base=$file; break }
        }
    }
    if (!$base) {
        Write-Host 'Installing Python 3.12.10 for this user without changing PATH.'
        $installer=Join-Path $PSScriptRoot 'python-3.12.10-amd64.exe'
        Invoke-WebRequest -UseBasicParsing 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe' -OutFile $installer
        $sig=Get-AuthenticodeSignature -LiteralPath $installer
        if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'Python Software Foundation') { throw 'Python installer signature check failed' }
        $proc=Start-Process -FilePath $installer -ArgumentList '/quiet InstallAllUsers=0 Include_launcher=0 Include_test=0 PrependPath=0 Include_pip=1 AssociateFiles=0 Shortcuts=0' -WindowStyle Hidden -Wait -PassThru
        if ($proc.ExitCode -ne 0 -or !(Test-Path -LiteralPath $local)) { throw 'Install Python 3.12 x64 from python.org and retry.' }
        $base=$local
    }
    Run-Checked $base @('-m','venv','.venv')
}
Run-Checked $venv @('verify_bundle.py')
Run-Checked $venv @('-m','pip','install','--upgrade','pip')
Run-Checked $venv @('-m','pip','install','--timeout','120','--retries','5','torch==2.12.0+cu126','torchvision==0.27.0+cu126','--index-url','https://download.pytorch.org/whl/cu126')
Run-Checked $venv @('-m','pip','install','-r','requirements.txt')
Run-Checked $venv @('-m','pip','check')
Run-Checked $venv @('check_gpu.py')
Write-Host 'PASS - Next: 02_TEST.cmd'
