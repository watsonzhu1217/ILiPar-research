param(
    [Parameter(Mandatory=$true)][string]$MatrixDir,
    [double]$BatchDelay = 0.15
)
$ErrorActionPreference = 'Stop'
$scriptPath = Join-Path $PSScriptRoot 'synthetic_background_manager.py'
$pythonPath = (Join-Path $PSScriptRoot '..\..\.venv-ilipar-dw\Scripts\python.exe')
$matrixPath = [System.IO.Path]::GetFullPath($MatrixDir)
[System.IO.Directory]::CreateDirectory($matrixPath) | Out-Null
$logToken = [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-fffffff')
$stdoutPath = Join-Path $matrixPath ("manager.$logToken.stdout.log")
$stderrPath = Join-Path $matrixPath ("manager.$logToken.stderr.log")
$arguments = '-B "{0}" --matrix-dir "{1}" --batch-delay {2}' -f $scriptPath, $matrixPath, $BatchDelay.ToString([System.Globalization.CultureInfo]::InvariantCulture)
$process = Start-Process -FilePath $pythonPath -ArgumentList $arguments -WorkingDirectory (Join-Path $PSScriptRoot '..\..') -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -WindowStyle Hidden -PassThru
$process.Id
