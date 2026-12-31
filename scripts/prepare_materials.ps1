<#
.SYNOPSIS
  Prepare every input the thesis pipeline needs, with live progress in this window.

  1. Preflight (disk space, curl.exe, tar.exe, py.exe)
  2. Dataset archive: Mendeley Data cp65skff89 V1 (size + SHA-256 verified; resumable)
  3. Extract to data\extracted\ (1,583 JPG expected)
  4. Python 3.13 runtime via the Python install manager (TensorFlow 2.20 needs Python <= 3.13)
  5. Virtual environment .venv (Python 3.13)
  6. Packages from requirements.txt (+ pip check, pip freeze)
  7. Keras ImageNet weights for EfficientNet-B0 and B2 (hash-checked by Keras)

  Idempotent: steps whose result is already valid are verified and skipped.
  Progress lines are appended to logs\prepare_status.log.

.EXAMPLE
  powershell -NoExit -ExecutionPolicy Bypass -File scripts\prepare_materials.ps1
#>
[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $Root
try { $Host.UI.RawUI.WindowTitle = 'Thesis - prepare materials' } catch { }

$DatasetUrl  = 'https://data.mendeley.com/public-api/zip/cp65skff89/download/1'
$ZipPath     = Join-Path $Root 'data\raw\cp65skff89_v1.zip'
$ZipSize     = [int64]137334296
$ZipSha256   = '60255F274E1A6663FEC698599CB580B2C6EF4186D9F0A68A5085EF0D7B6E806B'
$ExtractDir  = Join-Path $Root 'data\extracted'
$DatasetDir  = Join-Path $ExtractDir 'Image Dataset of Oil Palm Leaf Diseases'
$ExpectedJpg = 1583
$VenvPython  = Join-Path $Root '.venv\Scripts\python.exe'
$LogDir      = Join-Path $Root 'logs'
$StatusLog   = Join-Path $LogDir 'prepare_status.log'
$Curl        = Join-Path $env:SystemRoot 'System32\curl.exe'
$Tar         = Join-Path $env:SystemRoot 'System32\tar.exe'
$TotalSteps  = 7
$env:PYTHONUNBUFFERED = '1'

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Status {
    # Logging must never abort the run: open with FileShare.ReadWrite (readers may hold the
    # file) and retry briefly if an antivirus scan or another reader has it locked.
    param([string]$Message, [string]$Color = 'Gray')
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Message
    for ($try = 1; $try -le 20; $try++) {
        try {
            $fs = [System.IO.File]::Open($StatusLog, 'Append', 'Write', 'ReadWrite')
            try {
                $bytes = [System.Text.Encoding]::UTF8.GetBytes($line + "`r`n")
                $fs.Write($bytes, 0, $bytes.Length)
            } finally { $fs.Dispose() }
            break
        } catch {
            if ($try -eq 20) { Write-Host "(status log not writable: $($_.Exception.Message))" -ForegroundColor DarkYellow }
            Start-Sleep -Milliseconds 250
        }
    }
    Write-Host $line -ForegroundColor $Color
}
function Start-Step([int]$N, [string]$Name) {
    Write-Host ''
    Write-Host ('=' * 78) -ForegroundColor DarkCyan
    Write-Status ('STEP {0}/{1} {2}: START' -f $N, $TotalSteps, $Name) 'Cyan'
}
function Complete-Step([int]$N, [string]$Name, [string]$Detail, [string]$Kind = 'OK') {
    $color = if ($Kind -eq 'SKIP') { 'DarkGreen' } else { 'Green' }
    Write-Status ('STEP {0}/{1} {2}: {3} {4}' -f $N, $TotalSteps, $Name, $Kind, $Detail) $color
}
function Assert-Exit([string]$What) {
    if ($LASTEXITCODE -ne 0) { throw "$What failed (exit code $LASTEXITCODE)" }
}
function Test-Archive([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if ((Get-Item -LiteralPath $Path).Length -ne $ZipSize) { return $false }
    return ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $ZipSha256)
}
function Get-FileCount([string]$Dir) {
    if (-not (Test-Path -LiteralPath $Dir -PathType Container)) { return 0 }
    return @(Get-ChildItem -LiteralPath $Dir -Recurse -File).Count
}

$started = Get-Date
$Transcript = Join-Path $LogDir ('prepare_transcript_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss'))
try { Start-Transcript -LiteralPath $Transcript | Out-Null } catch { }
Write-Status ('=== prepare_materials.ps1 started in {0} (transcript {1}) ===' -f $Root, $Transcript) 'White'

try {
    # ------------------------------------------------------------------ 1
    $name = 'preflight'
    Start-Step 1 $name
    foreach ($tool in @($Curl, $Tar)) {
        if (-not (Test-Path -LiteralPath $tool)) { throw "$tool not found" }
    }
    $Py = (Get-Command py.exe -ErrorAction Stop).Source
    $freeGB = [math]::Round((Get-Item -LiteralPath $Root).PSDrive.Free / 1GB, 1)
    if ($freeGB -lt 5) { throw "Only $freeGB GB free on the project drive; need >= 5 GB" }
    Complete-Step 1 $name ("free={0} GB; py={1}" -f $freeGB, $Py)

    # ------------------------------------------------------------------ 2
    $name = 'dataset archive (Mendeley cp65skff89 V1)'
    Start-Step 2 $name
    if (Test-Archive $ZipPath) {
        Complete-Step 2 $name 'existing archive matches size and SHA-256' 'SKIP'
    } else {
        if (Test-Path -LiteralPath $ZipPath) {
            $old = Get-Item -LiteralPath $ZipPath
            $oldHash = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash
            Write-Status ("WARN existing archive invalid: {0} bytes (expected {1}), SHA-256 {2}; it is replaced only after a verified download" -f $old.Length, $ZipSize, $oldHash) 'Yellow'
        }
        $tmp = "$ZipPath.download"
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $ZipPath) | Out-Null
        for ($attempt = 1; $attempt -le 3; $attempt++) {
            Write-Status ("download attempt {0}/3 -> {1}" -f $attempt, $tmp)
            # -C - resumes a partial .download file; each retry gets a fresh signed S3 URL via the redirect.
            & $Curl -L --fail --retry 5 --retry-delay 5 --retry-all-errors --connect-timeout 30 -C - -o $tmp $DatasetUrl
            $code = $LASTEXITCODE
            if (Test-Archive $tmp) { break }
            $len = 0
            if (Test-Path -LiteralPath $tmp) { $len = (Get-Item -LiteralPath $tmp).Length }
            Write-Status ("WARN attempt {0}: curl exit {1}, {2} bytes, archive not valid yet" -f $attempt, $code, $len) 'Yellow'
            if ($len -ge $ZipSize) { Remove-Item -LiteralPath $tmp -Force }  # complete but wrong hash: restart clean
        }
        if (-not (Test-Archive $tmp)) { throw 'Downloaded archive failed size/SHA-256 verification' }
        Move-Item -LiteralPath $tmp -Destination $ZipPath -Force
        Complete-Step 2 $name ("{0} bytes, SHA-256 {1}" -f $ZipSize, $ZipSha256)
    }

    # ------------------------------------------------------------------ 3
    $name = 'extract dataset'
    Start-Step 3 $name
    $count = Get-FileCount $DatasetDir
    if ($count -eq $ExpectedJpg -and (Get-FileCount $ExtractDir) -eq $ExpectedJpg) {
        Complete-Step 3 $name ("{0} files already present" -f $count) 'SKIP'
    } else {
        if (Test-Path -LiteralPath $ExtractDir) {
            $aside = '{0}.incomplete-{1}' -f $ExtractDir, (Get-Date -Format 'yyyyMMddHHmmss')
            Write-Status ("WARN {0} has {1} files (expected {2}); moving it to {3}" -f $ExtractDir, $count, $ExpectedJpg, $aside) 'Yellow'
            Move-Item -LiteralPath $ExtractDir -Destination $aside
        }
        New-Item -ItemType Directory -Path $ExtractDir | Out-Null
        # bsdtar reads zip, refuses absolute and '..' member paths by default, -v lists each file live.
        & $Tar -xvf $ZipPath -C $ExtractDir
        Assert-Exit 'tar extraction'
        $count = Get-FileCount $DatasetDir
        $all = Get-FileCount $ExtractDir
        if ($count -ne $ExpectedJpg -or $all -ne $ExpectedJpg) {
            throw "Extraction produced $count files in the dataset folder and $all in total; expected $ExpectedJpg"
        }
        Complete-Step 3 $name ("{0} files in {1}" -f $count, $DatasetDir)
    }

    # ------------------------------------------------------------------ 4
    $name = 'Python 3.13 runtime'
    Start-Step 4 $name
    & $Py -V:3.13 -c "import sys; print(sys.version)"
    if ($LASTEXITCODE -eq 0) {
        Complete-Step 4 $name 'already installed' 'SKIP'
    } else {
        Write-Status 'installing Python 3.13 with the Python install manager (py install -y 3.13)'
        & $Py install -y 3.13
        Assert-Exit 'py install 3.13'
        & $Py -V:3.13 -c "import sys; print(sys.version)"
        Assert-Exit 'Python 3.13 check'
        Complete-Step 4 $name 'installed'
    }

    # ------------------------------------------------------------------ 5
    $name = 'virtual environment .venv'
    Start-Step 5 $name
    if (Test-Path -LiteralPath $VenvPython) {
        $ver = (& $VenvPython -c "import platform; print(platform.python_version())").Trim()
        Assert-Exit '.venv python'
        if (-not $ver.StartsWith('3.13.')) {
            throw ".venv exists with Python $ver; TensorFlow 2.20 needs 3.13. Rename or remove .venv yourself, then re-run."
        }
        Complete-Step 5 $name ("existing .venv, Python {0}" -f $ver) 'SKIP'
    } else {
        & $Py -V:3.13 -m venv .venv
        Assert-Exit 'venv creation'
        $ver = (& $VenvPython -c "import platform; print(platform.python_version())").Trim()
        Complete-Step 5 $name ("created, Python {0}" -f $ver)
    }

    # ------------------------------------------------------------------ 6
    $name = 'packages (requirements.txt)'
    Start-Step 6 $name
    & $VenvPython -m pip install --upgrade pip --progress-bar on
    Assert-Exit 'pip upgrade'
    & $VenvPython -m pip install --progress-bar on -r requirements.txt --log (Join-Path $LogDir 'pip_install.log')
    Assert-Exit 'pip install -r requirements.txt'
    & $VenvPython -m pip check
    if ($LASTEXITCODE -ne 0) { Write-Status 'WARN pip check reported dependency conflicts (see window output)' 'Yellow' }
    & $VenvPython -m pip freeze | Set-Content -LiteralPath (Join-Path $LogDir 'pip_freeze.txt') -Encoding UTF8
    Complete-Step 6 $name 'installed; freeze written to logs\pip_freeze.txt'

    # ------------------------------------------------------------------ 7
    $name = 'ImageNet weights EfficientNet-B0/B2'
    Start-Step 7 $name
    & $VenvPython -I (Join-Path $PSScriptRoot 'fetch_imagenet_weights.py')
    Assert-Exit 'ImageNet weight download'
    Complete-Step 7 $name ("cached in {0}" -f (Join-Path $env:USERPROFILE '.keras\models'))

    $mins = [math]::Round(((Get-Date) - $started).TotalMinutes, 1)
    Write-Host ''
    Write-Status ("ALL DONE in {0} min. Next: QA (scripts\qa_materials.py)." -f $mins) 'Green'
    $exitCode = 0
} catch {
    Write-Status ("ABORTED at '{0}': {1}" -f $name, $_.Exception.Message) 'Red'
    Write-Host ($_.ScriptStackTrace) -ForegroundColor DarkRed
    $exitCode = 1
} finally {
    try { Stop-Transcript | Out-Null } catch { }
}
exit $exitCode
