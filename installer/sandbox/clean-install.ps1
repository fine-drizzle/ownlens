<#
  Clean-machine install test. Runs INSIDE Windows Sandbox (started from the
  .wsb that new-sandbox-config.ps1 writes); every result lands in C:\lis\results,
  which is mapped to installer\build\sandbox\results on the host.

    1. install    - the newest OwnLens-Setup-*.exe, silent, with the
                    environment step (no NVIDIA driver here -> CPU torch)
    2. first-run  - OwnLens.exe until /healthz answers, then until the
                    first-start model downloads go quiet; close the window
    3. gpu-torch  - setup.ps1 -RepairTorch -TorchVariant cu132, only to measure
                    the GPU wheel download (CUDA itself cannot run in here)

  Each phase records wall time and bytes received by the network adapters.
  summary.txt ends with "DONE" when everything has finished.
#>
param(
    [string]$Installers = 'C:\lis\installer',
    [string]$Results = 'C:\lis\results',
    [switch]$SkipGpu
)
$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force -Path $Results | Out-Null
$summary = Join-Path $Results 'summary.txt'
Start-Transcript -Path (Join-Path $Results 'transcript.txt') -Force | Out-Null

$App = Join-Path $env:LOCALAPPDATA 'Programs\OwnLens'

function Note([string]$Text) {
    $line = '{0:yyyy-MM-dd HH:mm:ss} {1}' -f (Get-Date), $Text
    # The host may be reading summary.txt at that moment (a watcher): retry instead of losing the line.
    for ($i = 0; $i -lt 10; $i++) {
        try { Add-Content -Path $summary -Value $line -Encoding utf8 -ErrorAction Stop; break }
        catch { Start-Sleep -Milliseconds 300 }
    }
    Write-Host $line
}

function Get-RxBytes {
    try { return [int64](Get-NetAdapterStatistics -ErrorAction Stop | Measure-Object ReceivedBytes -Sum).Sum }
    catch { return [int64]-1 }
}

function Start-Phase { return @{ Time = Get-Date; Rx = Get-RxBytes } }

function Stop-Phase($Name, $Phase) {
    $sec = ((Get-Date) - $Phase.Time).TotalSeconds
    $rx = Get-RxBytes
    $mb = if ($rx -ge 0 -and $Phase.Rx -ge 0) { '{0:N0} MB' -f (($rx - $Phase.Rx) / 1MB) } else { 'n/a' }
    Note ('[{0}] {1:N0} s ({2:N1} min), received {3}' -f $Name, $sec, ($sec / 60), $mb)
}

function Copy-AppLogs([string]$Suffix) {
    foreach ($n in 'install.log', 'desktop.log', 'server.log') {
        $src = Join-Path $App "logs\$n"
        if (Test-Path $src) { Copy-Item $src (Join-Path $Results ($n -replace '\.log$', "-$Suffix.log")) -Force }
    }
}

function Wait-Health([int]$TimeoutSec) {
    $deadline = (Get-Date).AddSeconds($TimeoutSec)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest 'http://127.0.0.1:8010/healthz' -UseBasicParsing -TimeoutSec 2
            if ($r.StatusCode -eq 200) { return $true }
        } catch {}
        Start-Sleep -Seconds 1
    }
    return $false
}

function Get-PeSubsystem([string]$Path) {
    $b = [IO.File]::ReadAllBytes($Path)
    $pe = [BitConverter]::ToInt32($b, 0x3C)
    return [BitConverter]::ToUInt16($b, $pe + 24 + 68)
}

# Mirror install.log out of the sandbox every few seconds: if a step hangs or
# the sandbox is closed early, the host still has the log up to that point.
$mirror = Start-Job -ArgumentList (Join-Path $App 'logs\install.log'), (Join-Path $Results 'install-live.log') -ScriptBlock {
    param($src, $dst)
    while ($true) {
        if (Test-Path $src) { Copy-Item $src $dst -Force -ErrorAction SilentlyContinue }
        Start-Sleep -Seconds 3
    }
}

# ---------- machine ----------
$os = Get-CimInstance Win32_OperatingSystem
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
Note ('machine: {0} build {1}, {2} logical CPUs, {3:N1} GB RAM' -f $os.Caption, $os.BuildNumber,
    $cpu.NumberOfLogicalProcessors, ($os.TotalVisibleMemorySize / 1MB))
$wv2 = $null
foreach ($k in 'HKLM:\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}',
               'HKCU:\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}') {
    try { $wv2 = (Get-ItemProperty $k -ErrorAction Stop).pv; break } catch {}
}
Note ('preinstalled: WebView2={0} python={1} py={2} uv={3} nvidia-smi={4}' -f $wv2,
    [bool](Get-Command python -ErrorAction SilentlyContinue), [bool](Get-Command py -ErrorAction SilentlyContinue),
    [bool](Get-Command uv -ErrorAction SilentlyContinue), [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue))

# ---------- 1. install ----------
$setup = Get-ChildItem $Installers -Filter 'OwnLens-Setup-*.exe' | Sort-Object LastWriteTime | Select-Object -Last 1
if (-not $setup) { Note "no installer in $Installers"; Note 'DONE'; exit 1 }
$local = Join-Path $env:TEMP $setup.Name
Copy-Item $setup.FullName $local -Force
Note "installer: $($setup.Name) ($('{0:N1}' -f ($setup.Length / 1MB)) MB)"

$ph = Start-Phase
$p = Start-Process $local -Wait -PassThru -ArgumentList @(
    '/SILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/LOG=`"$(Join-Path $Results 'inno.log')`"")
Stop-Phase 'install' $ph
Note "setup exit code: $($p.ExitCode)"
$stamp = Join-Path $App '.venv\.lis-install-stamp'
if (Test-Path $stamp) { Get-Content $stamp | ForEach-Object { Note "stamp: $_" } } else { Note 'stamp: MISSING (environment not ready)' }
Copy-AppLogs 'install'

# ---------- 2. first run ----------
$exe = Join-Path $App 'OwnLens.exe'
if ((Test-Path $exe) -and (Test-Path $stamp)) {
    $pyw = Join-Path $App '.venv\Scripts\pythonw.exe'
    Note "pythonw.exe subsystem: $(Get-PeSubsystem $pyw) (2 = GUI)"
    $ph = Start-Phase
    Start-Process $exe -WorkingDirectory $App
    $up = Wait-Health 600
    Stop-Phase 'first-run healthz' $ph
    Note "healthz answered: $up"
    # The first start downloads models in the background: quiet = under 1 MB in 30 s (max 15 min).
    $ph = Start-Phase
    $deadline = (Get-Date).AddMinutes(15)
    $quiet = 0
    while ((Get-Date) -lt $deadline -and $quiet -lt 3) {
        $before = Get-RxBytes
        Start-Sleep -Seconds 10
        if ((Get-RxBytes) - $before -lt 1MB / 3) { $quiet++ } else { $quiet = 0 }
    }
    Stop-Phase 'first-run model downloads' $ph
    $models = Join-Path $App 'data\models'
    if (Test-Path $models) {
        Note ('data\models: {0:N0} MB' -f ((Get-ChildItem $models -Recurse -File | Measure-Object Length -Sum).Sum / 1MB))
    }
    Get-Process | Where-Object { $_.MainWindowTitle } | ForEach-Object { Note "window: $($_.ProcessName) '$($_.MainWindowTitle)'" }
    $w = Get-Process | Where-Object { $_.MainWindowTitle -eq 'OwnLens' } | Select-Object -First 1
    if ($w) {
        $t = Get-Date
        $null = $w.CloseMainWindow()
        $null = $w.WaitForExit(120000)
        Note ('window closed: {0} after {1:N0} s' -f $w.HasExited, ((Get-Date) - $t).TotalSeconds)
    } else { Note 'window: NOT FOUND' }
    Start-Sleep -Seconds 3
    Copy-AppLogs 'firstrun'
} else { Note 'first-run skipped: app or environment missing' }

# ---------- 3. GPU torch download size ----------
if (-not $SkipGpu -and (Test-Path $stamp)) {
    $ph = Start-Phase
    $ps = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'
    $p = Start-Process $ps -Wait -PassThru -WorkingDirectory $App -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$(Join-Path $App 'scripts\setup.ps1')`"",
        '-EnsureOnly', '-RepairTorch', '-TorchVariant', 'cu132', '-NoPrompt')
    Stop-Phase 'gpu-torch cu132' $ph
    Note "setup.ps1 cu132 exit code: $($p.ExitCode)"
    if (Test-Path $stamp) { Get-Content $stamp | ForEach-Object { Note "stamp: $_" } }
    Copy-AppLogs 'gpu'
}

Note ('disk: .venv {0:N0} MB' -f ((Get-ChildItem (Join-Path $App '.venv') -Recurse -File -ErrorAction SilentlyContinue | Measure-Object Length -Sum).Sum / 1MB))
Note 'DONE'
Stop-Job $mirror -ErrorAction SilentlyContinue
Stop-Transcript | Out-Null
