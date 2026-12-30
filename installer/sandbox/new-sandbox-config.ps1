<#
  Write installer\build\sandbox\clean-install.wsb for the clean-machine test,
  then (unless -NoStart) open it in Windows Sandbox.

    powershell -ExecutionPolicy Bypass -File installer\sandbox\new-sandbox-config.ps1

  Needs the "Windows Sandbox" optional feature (Windows Pro/Enterprise, admin
  + reboot to enable once). A .wsb file needs absolute host paths, so it is
  generated rather than committed. Results: installer\build\sandbox\results.
  Run installer\build.ps1 first; the newest Setup exe in build\out is tested.
#>
param(
    [switch]$NoStart,
    [switch]$SkipGpu,
    [int]$MemoryMB = 8192
)
$ErrorActionPreference = 'Stop'

$Here      = $PSScriptRoot
$Installer = Split-Path -Parent $Here
$Out       = Join-Path $Installer 'build\out'
$Box       = Join-Path $Installer 'build\sandbox'
$Results   = Join-Path $Box 'results'

if (-not (Get-ChildItem $Out -Filter 'OwnLens-Setup-*.exe' -ErrorAction SilentlyContinue)) {
    throw "No installer in $Out. Run installer\build.ps1 first."
}
if (Test-Path $Results) { Remove-Item $Results -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Results | Out-Null

$extra = if ($SkipGpu) { ' -SkipGpu' } else { '' }
$esc = { param($s) [Security.SecurityElement]::Escape($s) }
$wsb = @"
<Configuration>
  <MemoryInMB>$MemoryMB</MemoryInMB>
  <Networking>Enable</Networking>
  <ClipboardRedirection>Disable</ClipboardRedirection>
  <MappedFolders>
    <MappedFolder>
      <HostFolder>$(& $esc $Out)</HostFolder>
      <SandboxFolder>C:\lis\installer</SandboxFolder>
      <ReadOnly>true</ReadOnly>
    </MappedFolder>
    <MappedFolder>
      <HostFolder>$(& $esc $Here)</HostFolder>
      <SandboxFolder>C:\lis\tools</SandboxFolder>
      <ReadOnly>true</ReadOnly>
    </MappedFolder>
    <MappedFolder>
      <HostFolder>$(& $esc $Results)</HostFolder>
      <SandboxFolder>C:\lis\results</SandboxFolder>
      <ReadOnly>false</ReadOnly>
    </MappedFolder>
  </MappedFolders>
  <LogonCommand>
    <Command>powershell.exe -NoProfile -ExecutionPolicy Bypass -File C:\lis\tools\clean-install.ps1$extra</Command>
  </LogonCommand>
</Configuration>
"@
$path = Join-Path $Box 'clean-install.wsb'
Set-Content -Path $path -Value $wsb -Encoding UTF8
Write-Host "wrote $path"
Write-Host "results -> $Results (summary.txt ends with DONE)"

if (-not $NoStart) {
    $exe = Join-Path $env:SystemRoot 'System32\WindowsSandbox.exe'
    if (-not (Test-Path $exe)) {
        throw 'Windows Sandbox is not enabled. As admin: Enable-WindowsOptionalFeature -Online -FeatureName Containers-DisposableClientVM -All, then reboot.'
    }
    Start-Process $exe -ArgumentList "`"$path`""
}
