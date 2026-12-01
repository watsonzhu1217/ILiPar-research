param(
    [Parameter(Mandatory=$true)][string]$MatrixId,
    [Parameter(Mandatory=$true)][string]$Authorization,
    [switch]$ConfirmFormalTraining
)
$ErrorActionPreference = 'Stop'
if (-not $ConfirmFormalTraining) { throw 'Explicit -ConfirmFormalTraining is required.' }
if ($MatrixId -notmatch '^[A-Za-z0-9_-]+$') { throw 'Unsafe matrix ID.' }
$round = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$repo = (Resolve-Path (Join-Path $round '..')).Path
$python = Join-Path $repo '.venv-ilipar-dw\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw 'Reviewed Python environment missing.' }
$runner = Join-Path $round 'scripts\run_matrix.py'
& $python -B $runner --check-authorization --matrix-id $MatrixId --authorization $Authorization --confirm-formal-training
if ($LASTEXITCODE -ne 0) { throw 'Authorization/preflight failed; no background process started.' }
$directory = Join-Path $repo ('training_runs\' + $MatrixId)
New-Item -ItemType Directory -Path (Join-Path $directory 'logs') -Force | Out-Null
$stamp = Get-Date -Format 'yyyyMMdd-HHmmssfff'
$stdout = Join-Path $directory ('logs\manager-' + $stamp + '.stdout.log')
$stderr = Join-Path $directory ('logs\manager-' + $stamp + '.stderr.log')
$arguments = @('-B', ('"' + $runner + '"'), '--execute', '--matrix-id', $MatrixId,
               '--authorization', ('"' + $Authorization + '"'), '--confirm-formal-training')
$process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $repo `
    -RedirectStandardOutput $stdout -RedirectStandardError $stderr -WindowStyle Hidden -PassThru
$process.Id | Set-Content -LiteralPath (Join-Path $directory 'manager.pid') -NoNewline
Write-Output ('Started hidden matrix manager PID ' + $process.Id)
