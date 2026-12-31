<#
.SYNOPSIS
  Run the MedAgentX evaluation for a fixed time budget, then stop. Safe to interrupt and rerun.

.DESCRIPTION
  Every finished (system, question) pair is appended to research/evaluation_results/runs/*.jsonl
  as soon as it completes, and the runner skips pairs that already exist. If the PC shuts down,
  at most the question in progress is lost. Rerun this script later and it continues.

  Jobs run in order. A job that is already finished costs about a minute (model and index load).
  The queue is breadth first: every benchmark gets a small sample before any gets a large one.

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\research\run_session.ps1 -Minutes 60
#>
param(
    [double]$Minutes = 60,
    [string]$Data = "C:\medagentx_data"
)

$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..\..")
Set-Location $root
$py = Join-Path $root ".venv\Scripts\python.exe"
$server = Join-Path $Data "llama\llama-server.exe"
$model = Join-Path $Data "models\qwen2.5-3b-instruct-q4_k_m.gguf"
$deadline = (Get-Date).AddMinutes($Minutes)

# name, benchmark, n, systems. ACMR always runs in probe mode (force_rounds=2) so replay stays exact.
$jobs = @(
    @{ b = "medqa";    n = 40;  s = "b0,b1,b7,acmr" },
    @{ b = "pubmedqa"; n = 30;  s = "b0,b1,b7,acmr" },
    @{ b = "medmcqa";  n = 30;  s = "b0,b1,b7,acmr" },
    @{ b = "medqa";    n = 40;  s = "b2,b3,b4,b5" },
    @{ b = "pubmedqa"; n = 30;  s = "b2,b3,b4,b5" },
    @{ b = "medmcqa";  n = 30;  s = "b2,b3,b4,b5" },
    @{ b = "medqa";    n = 100; s = "b0,b1,b7,acmr" },
    @{ b = "pubmedqa"; n = 60;  s = "b0,b1,b7,acmr" },
    @{ b = "medmcqa";  n = 60;  s = "b0,b1,b7,acmr" },
    @{ b = "medqa";    n = 100; s = "b2,b3,b4,b5" },
    @{ b = "pubmedqa"; n = 60;  s = "b2,b3,b4,b5" },
    @{ b = "medmcqa";  n = 60;  s = "b2,b3,b4,b5" }
)

function Test-Server {
    try { (Invoke-WebRequest "http://127.0.0.1:8081/health" -TimeoutSec 3 -UseBasicParsing).StatusCode -eq 200 }
    catch { $false }
}

$startedServer = $false
if (-not (Test-Server)) {
    Write-Host "Starting llama-server..."
    Start-Process $server -ArgumentList "-m", $model, "--port", "8081", "-c", "8192", "-t", "12", "-np", "1" `
        -WindowStyle Hidden -RedirectStandardOutput (Join-Path $Data "llama\server.out") `
        -RedirectStandardError (Join-Path $Data "llama\server.err") | Out-Null
    $startedServer = $true
    for ($i = 0; $i -lt 30 -and -not (Test-Server); $i++) { Start-Sleep 2 }
    if (-not (Test-Server)) { throw "llama-server did not become healthy" }
}

try {
    foreach ($j in $jobs) {
        $left = ($deadline - (Get-Date)).TotalMinutes
        if ($left -lt 3) { Write-Host "Time budget used up."; break }
        Write-Host ("[{0:HH:mm}] {1} n={2} systems={3} ({4:N0} min left)" -f (Get-Date), $j.b, $j.n, $j.s, $left)
        $args = @("scripts\research\run_eval.py", "--benchmark", $j.b, "--split", "test", "--n", $j.n,
                  "--systems", $j.s, "--max-minutes", [math]::Floor($left - 1),
                  "--acmr-config", '{\"force_rounds\":2}')
        $log = Join-Path $Data ("session_{0}_{1}_{2}.log" -f $j.b, $j.n, ($j.s -replace ",", ""))
        $p = Start-Process $py -ArgumentList $args -NoNewWindow -PassThru -Wait `
            -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
        if ($p.ExitCode -ne 0) { Write-Warning "job exited with code $($p.ExitCode); see $log.err" }
    }
}
finally {
    if ($startedServer) { Get-Process llama-server -ErrorAction SilentlyContinue | Stop-Process -Force }
}

Write-Host "`nProgress (finished questions per run file):"
Get-ChildItem research\evaluation_results\runs\*.jsonl | ForEach-Object {
    "{0,-55} {1}" -f $_.BaseName, @(Get-Content $_.FullName | Where-Object { $_.Trim() }).Count
}
Write-Host "`nRegenerating tables..."
& $py scripts\research\make_results.py 2>&1 | Select-Object -Last 1
