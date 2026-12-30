<#
  Smoke test for a built OwnLens-Setup-*.exe, used by
  .github/workflows/installer.yml. Install, upgrade over itself, uninstall:

    powershell -ExecutionPolicy Bypass -File installer\ci\smoke-test.ps1 -Setup <exe> -Version 0.1.0

  The environment step (Python, PyTorch, several GB) is skipped with /skipenv=1;
  install-smoke.yml already runs scripts\setup.ps1 on a clean runner. This checks
  what only the installer does: payload, shortcut, uninstall entry, upgrade
  cleanup, and that uninstalling keeps data\.

  It installs per user into %LOCALAPPDATA%\Programs\OwnLens and
  removes it again, so run it on a CI runner or in Windows Sandbox, not on a
  machine with a real install.
#>
param(
    [Parameter(Mandatory)][string]$Setup,
    [Parameter(Mandatory)][string]$Version,
    [string]$LogDir = (Join-Path ([IO.Path]::GetTempPath()) 'lis-smoke')
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

$App      = Join-Path $env:LOCALAPPDATA 'Programs\OwnLens'
$Shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) 'OwnLens.lnk'
# AppId in installer\OwnLens.iss
$UninstallKey = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{8B4E2A61-6F3C-4E8B-9D2A-5C1F7E3B9A40}_is1'

$failures = New-Object System.Collections.Generic.List[string]
function Check([string]$What, [bool]$Ok) {
    if ($Ok) { Write-Host "ok    $What" } else { Write-Host "FAIL  $What" -ForegroundColor Red; $failures.Add($What) }
}

function Get-PeSubsystem([string]$Path) {
    $b = [IO.File]::ReadAllBytes($Path)
    $pe = [BitConverter]::ToInt32($b, 0x3C)
    return [BitConverter]::ToUInt16($b, $pe + 24 + 68)
}

function Invoke-Setup([string]$LogName) {
    $p = Start-Process -FilePath $Setup -Wait -PassThru -ArgumentList @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/skipenv=1', "/LOG=`"$(Join-Path $LogDir $LogName)`"")
    return $p.ExitCode
}

if (Test-Path $UninstallKey) { throw "OwnLens is already installed for this user; run this on a clean machine." }

# ---------- install ----------
Check 'install exits with 0' ((Invoke-Setup 'install.log') -eq 0)
foreach ($rel in 'OwnLens.exe', 'unins000.exe', 'app\main.py', 'app\desktop_window.py',
                 'scripts\setup.ps1', 'requirements.txt', 'requirements.lock', 'run.bat', 'static\app.ico', 'LICENSE') {
    Check "installed $rel" (Test-Path (Join-Path $App $rel))
}
foreach ($rel in 'tests', 'docs', 'installer', '.venv') {
    Check "did not install $rel" (-not (Test-Path (Join-Path $App $rel)))
}
$launcher = Join-Path $App 'OwnLens.exe'
if (Test-Path $launcher) { Check 'OwnLens.exe is a GUI program (no console window)' ((Get-PeSubsystem $launcher) -eq 2) }

Check 'Start menu shortcut' (Test-Path $Shortcut)
if (Test-Path $Shortcut) {
    $lnk = (New-Object -ComObject WScript.Shell).CreateShortcut($Shortcut)
    Check 'shortcut points at OwnLens.exe' ($lnk.TargetPath -eq $launcher)
}
$entry = Get-ItemProperty $UninstallKey -ErrorAction SilentlyContinue
Check 'uninstall entry in HKCU (per-user install)' ($null -ne $entry)
if ($entry) { Check "uninstall entry version is $Version (got $($entry.DisplayVersion))" ($entry.DisplayVersion -eq $Version) }

# ---------- upgrade over itself ----------
# A file that a newer version no longer ships must not survive an upgrade ([InstallDelete]).
$stale = Join-Path $App 'app\removed_in_this_version.py'
Set-Content -Path $stale -Value '# left over from an older version' -Encoding ascii
$data = Join-Path $App 'data\keep-me.txt'
New-Item -ItemType Directory -Force -Path (Split-Path $data) | Out-Null
Set-Content -Path $data -Value 'user data' -Encoding ascii
Check 'upgrade exits with 0' ((Invoke-Setup 'upgrade.log') -eq 0)
Check 'upgrade removed a stale app\*.py' (-not (Test-Path $stale))
Check 'upgrade kept data\' (Test-Path $data)

# ---------- uninstall ----------
$unins = Join-Path $App 'unins000.exe'
if (Test-Path $unins) {
    # The uninstaller copies itself to %TEMP% and exits; wait for the uninstall entry to go.
    Start-Process -FilePath $unins -Wait -ArgumentList @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', "/LOG=`"$(Join-Path $LogDir 'uninstall.log')`"")
    $deadline = (Get-Date).AddSeconds(120)
    while ((Test-Path $UninstallKey) -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 500 }
    Start-Sleep -Seconds 2
    Check 'uninstall removed the uninstall entry' (-not (Test-Path $UninstallKey))
    Check 'uninstall removed app\' (-not (Test-Path (Join-Path $App 'app')))
    Check 'uninstall removed OwnLens.exe' (-not (Test-Path $launcher))
    Check 'uninstall removed the Start menu shortcut' (-not (Test-Path $Shortcut))
    Check 'uninstall kept data\' (Test-Path $data)
} else {
    Check 'unins000.exe present for uninstall' $false
}
Remove-Item $App -Recurse -Force -ErrorAction SilentlyContinue

if ($failures.Count) { throw "$($failures.Count) smoke check(s) failed: $($failures -join '; ')" }
Write-Host 'installer smoke test passed' -ForegroundColor Green
