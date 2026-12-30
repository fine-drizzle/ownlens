<#
  Install a pinned Inno Setup into -Dir for building the installer on CI
  (.github/workflows/installer.yml). Prints the path of ISCC.exe.

    powershell -ExecutionPolicy Bypass -File installer\ci\install-inno.ps1 -Dir $env:RUNNER_TEMP\inno

  The download is checked against a pinned SHA256 (the value published in the
  winget manifest for this version), then installed with /PORTABLE=1: no
  uninstaller, no registry entries, no shortcuts, so it never touches an Inno
  Setup that is already installed on the machine.

  To move to a newer Inno Setup: change $Version, $Url and $Sha256 together
  (microsoft/winget-pkgs manifests/j/JRSoftware/InnoSetup/<version>), then build
  locally and check that ISCC still accepts installer\OwnLens.iss.
#>
param(
    [Parameter(Mandatory)][string]$Dir
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$Version = '6.7.3'
$Url     = 'https://github.com/jrsoftware/issrc/releases/download/is-6_7_3/innosetup-6.7.3.exe'
$Sha256  = '9C73C3BAE7ED48D44112A0F48E66742C00090BDB5BEF71D9D3C056C66E97B732'

$iscc = Join-Path $Dir 'ISCC.exe'
if (Test-Path $iscc) { Write-Output $iscc; return }

$exe = Join-Path ([IO.Path]::GetTempPath()) "innosetup-$Version-$([Guid]::NewGuid().ToString('N')).exe"
try {
    Invoke-WebRequest -Uri $Url -OutFile $exe -UseBasicParsing
    $hash = (Get-FileHash -Path $exe -Algorithm SHA256).Hash
    if ($hash -ne $Sha256) { throw "innosetup-$Version.exe SHA256 is $hash, expected $Sha256" }
    $p = Start-Process -FilePath $exe -Wait -PassThru -ArgumentList @(
        '/VERYSILENT', '/SUPPRESSMSGBOXES', '/NORESTART', '/SP-', '/PORTABLE=1', "/DIR=`"$Dir`"")
    if ($p.ExitCode -ne 0) { throw "Inno Setup installer exited with $($p.ExitCode)" }
} finally {
    Remove-Item $exe -Force -ErrorAction SilentlyContinue
}
if (-not (Test-Path $iscc)) { throw "ISCC.exe not found in $Dir after installing Inno Setup $Version" }
Write-Output $iscc
