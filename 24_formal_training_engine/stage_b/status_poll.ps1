param([Parameter(Mandatory=$true)][string]$MatrixId,
      [Parameter(Mandatory=$true)][string]$Result,
      [int]$Iterations = 250,
      [int]$DurationSeconds = 120)
$ErrorActionPreference = 'Continue'
$python = Join-Path $PSScriptRoot '..\..\.venv-ilipar-dw\Scripts\python.exe'
$control = Join-Path $PSScriptRoot '..\scripts\matrix_control.py'
$good = 0; $errors = 0; $readRetries = 0; $lastSeen = 0; $modelSeen = 0; $seedSeen = 0; $epochSeen = 0; $batchSeen = 0; $heartbeatSeen = 0
$errorSamples = @()
$watch = [System.Diagnostics.Stopwatch]::StartNew()
for ($i=0; ($i -lt $Iterations) -or ($watch.Elapsed.TotalSeconds -lt $DurationSeconds); $i++) {
    $raw = @()
    try {
        $raw = & $python -B $control status --matrix-id $MatrixId 2>&1
        if ($LASTEXITCODE -ne 0) { throw "native exit $LASTEXITCODE : $(($raw | Out-String))" }
        $value = ($raw -join "`n") | ConvertFrom-Json -ErrorAction Stop
        $good++
        $readRetries += [int]$value.io_retry_stats.read
        if ($null -ne $value.last_checkpoint) { $lastSeen++ }
        if ($null -ne $value.current_model) { $modelSeen++ }
        if ($null -ne $value.current_seed) { $seedSeen++ }
        if ($null -ne $value.current_epoch) { $epochSeen++ }
        if ($null -ne $value.current_batch) { $batchSeen++ }
        if ($null -ne $value.last_heartbeat_utc) { $heartbeatSeen++ }
    } catch {
        $errors++
        if ($errorSamples.Count -lt 5) { $errorSamples += ($_.ToString() + "`n" + ($raw | Out-String)) }
    }
}
@{successful_queries=$good; errors=$errors; read_retries=$readRetries; elapsed_seconds=$watch.Elapsed.TotalSeconds;
  checkpoint_seen=$lastSeen; model_seen=$modelSeen; seed_seen=$seedSeen;
  epoch_seen=$epochSeen; batch_seen=$batchSeen; heartbeat_seen=$heartbeatSeen;
  error_samples=$errorSamples} | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $Result -Encoding UTF8
