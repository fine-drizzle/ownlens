; OwnLens — per-user Windows installer.
;
; Build with installer\build.ps1, which stages the committed runtime files
; and OwnLens.exe into build\staging and passes /DStaging and
; /DAppVersion. The installer itself holds only code (a few MB): Python,
; torch and the models are fetched by scripts\setup.ps1 during install,
; exactly as run.bat does, so GPU/CPU detection stays automatic.
;
; Test switch: Setup.exe /skipenv=1 installs files and shortcuts without the
; (multi-GB) environment step.
;
; Save as UTF-8 with BOM so localized messages are not garbled.

#ifndef AppVersion
  #define AppVersion "0.1.0-dev"
#endif
#ifndef Staging
  #define Staging "build\staging"
#endif
#define AppName "OwnLens"
#define AppExe "OwnLens.exe"
; Must match APP_ID in app/desktop_window.py for taskbar grouping, pinned shortcuts, and AppMutex.
#define AppId "OwnLens.Desktop"

[Setup]
AppId={{8B4E2A61-6F3C-4E8B-9D2A-5C1F7E3B9A40}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=OwnLens contributors
; Per-user install without admin rights: {autopf} = %LOCALAPPDATA%\Programs
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DisableProgramGroupPage=yes
DisableDirPage=auto
OutputDir=build\out
OutputBaseFilename=OwnLens-Setup-{#AppVersion}
SetupIconFile=..\static\app.ico
UninstallDisplayIcon={app}\{#AppExe}
UninstallDisplayName={#AppName}
LicenseFile=..\LICENSE
WizardStyle=modern
ShowLanguageDialog=auto
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; Block upgrade/uninstall while running: locked DLLs would leave .venv half-replaced.
AppMutex={#AppId}.running
; Inno 6.7+ enables RedirectionGuard by default and propagates it to Exec child processes
; (despite docs saying otherwise). uv's %APPDATA%\uv\python\cpython-3.12-windows-x86_64-none
; is a user-created junction, which triggers os error 448 (untrusted mount point) and prevents
; setup.ps1 from creating .venv. This installer never elevates and writes only to user dirs.
RedirectionGuard=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "ja"; MessagesFile: "compiler:Languages\Japanese.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[InstallDelete]
; Remove old code before upgrading so deleted .py files cannot linger and be imported.
; Preserve data\ (library, models, recycle bin), logs\, and .venv\.
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\static"
Type: filesandordirs; Name: "{app}\scripts"

[Files]
Source: "{#Staging}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; AppUserModelID: "{#AppId}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; WorkingDir: "{app}"; AppUserModelID: "{#AppId}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: postinstall nowait skipifsilent; Check: EnvIsReady

[UninstallDelete]
; Artifacts created after install: venv, uv, and __pycache__ dirs.
; Intentionally preserve data\ (library, models, recycle bin) and logs\.
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.uv"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\static"
Type: filesandordirs; Name: "{app}\scripts"

[Code]
var
  EnvOk: Boolean;
  EnvFailed: Boolean;   // True if the env step ran and failed (/skipenv=1 does not count)

function UiLang(): String;
begin
  case GetUILanguage of
    $0404, $0C04, $1404: Result := 'zh-Hant';
    $0804, $1004: Result := 'zh-Hans';
    $0411: Result := 'ja';
  else
    Result := 'en';
  end;
end;

function EnvIsReady: Boolean;
begin
  Result := EnvOk;
end;

// Return non-zero if files installed but environment setup failed (for silent/managed deployments).
function GetCustomSetupExitCode: Integer;
begin
  if EnvFailed then
    Result := 9
  else
    Result := 0;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  Params: String;
  Lang: String;
  ErrText: String;
begin
  if CurStep <> ssPostInstall then
    exit;
  if ExpandConstant('{param:skipenv|0}') = '1' then
  begin
    EnvOk := False;
    exit;
  end;
  Lang := UiLang();
  if Lang = 'zh-Hant' then
    WizardForm.StatusLabel.Caption := '正在準備 Python 與 AI 環境（第一次需要下載約 1–3 GB，請稍候）…'
  else if Lang = 'zh-Hans' then
    WizardForm.StatusLabel.Caption := '正在准备 Python 与 AI 环境（首次需下载约 1–3 GB，请稍候）…'
  else if Lang = 'ja' then
    WizardForm.StatusLabel.Caption := 'Python と AI 環境を準備しています（初回は 1〜3 GB のダウンロードが必要です）…'
  else
    WizardForm.StatusLabel.Caption := 'Preparing the Python and AI environment (first run downloads ~1-3 GB)...';

  Params := '-NoProfile -ExecutionPolicy Bypass -File "' +
    ExpandConstant('{app}\scripts\setup.ps1') + '" -EnsureOnly';
  // Show install progress in a console window; on failure setup.ps1 pauses for Enter and writes logs\install.log.
  // For silent installs no one can press Enter, so exit immediately on failure.
  if WizardSilent then
    Params := Params + ' -NoPrompt';
  EnvOk := Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'), Params,
    ExpandConstant('{app}'), SW_SHOW, ewWaitUntilTerminated, ResultCode) and (ResultCode = 0);
  EnvFailed := not EnvOk;
  if not EnvOk then
  begin
    if Lang = 'zh-Hant' then
      ErrText := 'OwnLens 程式檔案已安裝，但 Python 環境沒有準備好。' + #13#10 +
        '詳細原因在 ' + ExpandConstant('{app}\logs\install.log') + #13#10 +
        '修好網路或空間後，從開始選單開啟 OwnLens 會自動再試一次。'
    else if Lang = 'zh-Hans' then
      ErrText := 'OwnLens 程序文件已安装，但 Python 环境尚未就绪。' + #13#10 +
        '详细原因见 ' + ExpandConstant('{app}\logs\install.log') + #13#10 +
        '修复网络或磁盘空间后，从开始菜单打开 OwnLens 将自动重试。'
    else if Lang = 'ja' then
      ErrText := 'OwnLens のファイルはインストールされましたが、Python 環境の準備が完了しませんでした。' + #13#10 +
        '詳細は ' + ExpandConstant('{app}\logs\install.log') + ' をご確認ください。' + #13#10 +
        'ネットワークや空き容量を確認した後、スタートメニューから OwnLens を起動すると再試行します。'
    else
      ErrText := 'OwnLens files were installed, but the Python environment is not ready.' + #13#10 +
        'See ' + ExpandConstant('{app}\logs\install.log') + ' for details.' + #13#10 +
        'Launching OwnLens from the Start menu will retry setup automatically.';
    MsgBox(ErrText, mbError, MB_OK);
  end;
end;
