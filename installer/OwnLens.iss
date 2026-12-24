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
; 本檔要存成 UTF-8 with BOM,中文/日文訊息才不會變亂碼。

#ifndef AppVersion
  #define AppVersion "0.1.0-dev"
#endif
#ifndef Staging
  #define Staging "build\staging"
#endif
#define AppName "OwnLens"
#define AppExe "OwnLens.exe"
; 與 app/desktop_window.py 的 APP_ID 相同：工作列分組、釘選捷徑、AppMutex 都靠它對上。
#define AppId "OwnLens.Desktop"

[Setup]
AppId={{8B4E2A61-6F3C-4E8B-9D2A-5C1F7E3B9A40}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=OwnLens contributors
; 每個使用者自己裝，不要管理員權限:{autopf} = %LOCALAPPDATA%\Programs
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
; 程式開著時不准升級/解除安裝：載入中的 DLL 被鎖，.venv 會只換掉一半。
AppMutex={#AppId}.running
; Inno 6.7 起預設開 RedirectionGuard,而且實際上會傳給 Exec 的子程序(文件說不會)。
; uv 的 %APPDATA%\uv\python\cpython-3.12-windows-x86_64-none 是使用者建立的 junction,
; 被擋就 os error 448(untrusted mount point),setup.ps1 建不了 .venv。
; 本安裝器不提權、只寫使用者自己的資料夾，關掉沒有提權面可防。
RedirectionGuard=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "ja"; MessagesFile: "compiler:Languages\Japanese.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[InstallDelete]
; 升級時先清掉舊版程式碼，免得新版已刪除的 .py 還留著被 import。
; data\(圖庫、模型、回收桶)、logs\、.venv\ 都不動。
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
; 安裝之後才產生的東西：環境、uv、各處的 __pycache__。
; 刻意不刪 data\(圖庫、模型、回收桶)與 logs\。
Type: filesandordirs; Name: "{app}\.venv"
Type: filesandordirs; Name: "{app}\.uv"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\static"
Type: filesandordirs; Name: "{app}\scripts"

[Code]
var
  EnvOk: Boolean;
  EnvFailed: Boolean;   // 跑過環境步驟而且失敗(/skipenv=1 不算)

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

// 檔案裝好但環境沒準備好時，離開碼不能是 0:靜默/派送安裝要能看得出失敗。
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
  // 主控台視窗顯示安裝進度;失敗時 setup.ps1 會停在「按 Enter 關閉」並寫好 logs\install.log。
  // 靜默安裝沒有人能按 Enter,改成失敗就直接結束。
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
