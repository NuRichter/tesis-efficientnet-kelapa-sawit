<#
.SYNOPSIS
  Run a project Python command in this window with live output, mirrored line by line to
  logs\<LogName>.log (UTF-8). The last log line is "EXIT <code>" so a watcher can stop.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\run_logged.ps1 -LogName bench_cpu -ArgString "src\run_matrix.py --execute --run-prefix bench_cpu_ --seeds 42 --scenarios S3 --extra --max-epochs 1"
  (ArgString is split on spaces, so arguments must not contain spaces.)
#>
param(
    [Parameter(Mandatory = $true)][string]$LogName,
    [Parameter(Mandatory = $true)][string]$ArgString
)
$PythonArgs = @($ArgString -split '\s+' | Where-Object { $_ })
$Root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $Root
try { $Host.UI.RawUI.WindowTitle = "Thesis - $LogName" } catch { }
$py = Join-Path $Root '.venv\Scripts\python.exe'
$log = Join-Path $Root ("logs\{0}.log" -f $LogName)
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
$env:PYTHONUNBUFFERED = '1'
$env:TF_CPP_MIN_LOG_LEVEL = '1'
$enc = New-Object System.Text.UTF8Encoding($false)

function Write-Log([string]$Line) {
    for ($i = 0; $i -lt 10; $i++) {
        try { [System.IO.File]::AppendAllText($log, $Line + "`r`n", $enc); return }
        catch { Start-Sleep -Milliseconds 100 }
    }
}

Write-Log ("[{0}] START {1} {2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $py, ($PythonArgs -join ' '))
$ErrorActionPreference = 'Continue'
& $py -u @PythonArgs 2>&1 | ForEach-Object {
    $line = "$_"
    Write-Log $line
    Write-Host $line
}
$code = $LASTEXITCODE
Write-Log ("[{0}] EXIT {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $code)
Write-Host ("EXIT {0}" -f $code) -ForegroundColor $(if ($code -eq 0) { 'Green' } else { 'Red' })
exit $code
