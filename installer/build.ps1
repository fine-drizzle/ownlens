<#
  Build the per-user installer and portable zip:
    installer\build\out\OwnLens-Setup-<version>.exe
    installer\build\out\OwnLens-Portable-<version>.zip

    powershell -ExecutionPolicy Bypass -File installer\build.ps1 -Version 0.1.0

  When -Version is omitted, uses __version__ from app/__init__.py plus "-dev".
  -Iscc specifies ISCC.exe (CI installs it to a temp folder via
  installer\ci\install-inno.ps1); when omitted, searches for a local Inno Setup 6 install.

  1. Stage the runtime files from git (-Ref, default HEAD). Only committed
     content is packaged, same rule as tools/public-export: an uncommitted
     edit can never ship by accident.
  2. Compile OwnLens.exe (installer\launcher\Launcher.cs) with the
     csc.exe that ships with Windows, icon embedded.
  3. Compile OwnLens.iss with Inno Setup 6 (ISCC.exe).
  4. Package OwnLens-Portable-<version>.zip from the same staged payload.

  Note: save as UTF-8 with BOM so Windows PowerShell 5.1 reads non-ASCII text properly.
#>
[CmdletBinding()]
param(
    [string]$Version,
    [string]$Ref = 'HEAD',
    [string]$Iscc
)
$ErrorActionPreference = 'Stop'

$Here    = $PSScriptRoot
$Root    = Split-Path -Parent $Here
$Build   = Join-Path $Here 'build'
$Staging = Join-Path $Build 'staging'

# Runtime payload only; tests, docs, design files, and research scripts are excluded.
# scripts/ uses an allowlist: include only setup, offline model packaging, and
# moment-upgrade utilities — no dev evaluation or research prototype scripts.
$Payload = @(
    'app', 'static',
    'scripts/setup.ps1',
    'scripts/pack-models.py', 'scripts/upgrade_moments.py',
    # Without requirements.lock, setup.ps1 falls back to unpinned ranges in requirements.txt.
    'requirements.txt', 'requirements.lock', 'config',
    'LICENSE', 'NOTICE', 'README.md',
    'run.bat', 'install-gpu.bat'
)
$Exclude = @()

function Find-Iscc {
    foreach ($p in @("$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
                     "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
                     "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe")) {
        if (Test-Path $p) { return $p }
    }
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    throw '找不到 Inno Setup 6(ISCC.exe)。安裝:winget install JRSoftware.InnoSetup --scope user'
}

if (-not $Version) {
    $init = (git -C $Root show "${Ref}:app/__init__.py") -join "`n"
    $m = [regex]::Match($init, '__version__\s*=\s*"([^"]+)"')
    if (-not $m.Success) { throw "$Ref 的 app/__init__.py 裡找不到 __version__" }
    $Version = $m.Groups[1].Value + '-dev'
}

# ---------- 1. payload ----------
if (Test-Path $Staging) { Remove-Item $Staging -Recurse -Force }
New-Item -ItemType Directory -Path $Staging -Force | Out-Null
$present = @(git -C $Root ls-tree --name-only $Ref -- $Payload)
$missing = @($Payload | Where-Object { $present -notcontains $_ })
if ($missing.Count) { throw "這些檔案不在 $Ref 裡(還沒 commit?):$($missing -join ', ')" }
# Stage via a temp file: Windows PowerShell 5.1 corrupts binary data piped between native executables.
$tar = Join-Path $Build 'payload.tar'
git -C $Root archive --format=tar -o $tar $Ref -- $Payload
if ($LASTEXITCODE) { throw 'git archive 失敗' }
tar -xf $tar -C $Staging
if ($LASTEXITCODE) { throw 'tar 解開失敗' }
Remove-Item $tar
foreach ($rel in $Exclude) { Remove-Item (Join-Path $Staging $rel) -Force -ErrorAction SilentlyContinue }

# ---------- 2. launcher ----------
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { throw "找不到 $csc(.NET Framework 4.x 應該隨 Windows 內建)" }
& $csc /nologo /target:winexe /optimize+ `
    "/out:$(Join-Path $Staging 'OwnLens.exe')" `
    "/win32icon:$(Join-Path $Staging 'static\app.ico')" `
    /r:System.Windows.Forms.dll `
    (Join-Path $Here 'launcher\Launcher.cs')
if ($LASTEXITCODE) { throw 'csc 編譯 launcher 失敗' }

# ---------- 3. installer ----------
$iscc = if ($Iscc) { $Iscc } else { Find-Iscc }
if (-not (Test-Path $iscc)) { throw "找不到 $iscc" }
& $iscc /Q "/DAppVersion=$Version" "/DStaging=$Staging" (Join-Path $Here 'OwnLens.iss')
if ($LASTEXITCODE) { throw 'ISCC 編譯安裝程式失敗' }

# ---------- 4. portable zip ----------
$portableRoot = Join-Path $Build 'portable\OwnLens'
if (Test-Path (Split-Path -Parent $portableRoot)) { Remove-Item (Split-Path -Parent $portableRoot) -Recurse -Force }
New-Item -ItemType Directory -Path $portableRoot -Force | Out-Null
Copy-Item -Path (Join-Path $Staging '*') -Destination $portableRoot -Recurse -Force
$portableZip = Join-Path $Build "out\OwnLens-Portable-$Version.zip"
if (Test-Path $portableZip) { Remove-Item $portableZip -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory((Split-Path -Parent $portableRoot), $portableZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

$out = Get-Item (Join-Path $Build "out\OwnLens-Setup-$Version.exe")
$zipItem = Get-Item $portableZip
$files = (Get-ChildItem $Staging -Recurse -File | Measure-Object Length -Sum)
Write-Host ("staged {0} files ({1:N1} MB) -> {2} ({3:N1} MB), {4} ({5:N1} MB)" -f
    $files.Count, ($files.Sum / 1MB), $out.FullName, ($out.Length / 1MB), $zipItem.Name, ($zipItem.Length / 1MB)) -ForegroundColor Green
