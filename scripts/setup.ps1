#Requires -Version 5.1
<#
  OwnLens — single entry point for environment setup and startup.
  run.bat / run_test.bat / install-gpu.bat all delegate here so installation
  logic exists in one place.

  Design goals:
    * Users do not need Python pre-installed — uv downloads it automatically.
    * Users do not need to know CUDA — CPU/GPU torch is chosen automatically.
    * Reproducible installs — other packages follow exact versions and hashes
      in requirements.lock (torch / torchvision / onnxruntime-gpu excepted,
      selected per machine).
    * Interrupted installs never leave a half-baked .venv — the stamp is
      written only upon completion; missing stamp triggers reinstall.
    * All install output goes to logs\install.log for issue reports.

  Note: save as UTF-8 with BOM so Windows PowerShell 5.1 does not decode
  non-ASCII localized messages using the system ANSI code page.
#>
[CmdletBinding()]
param(
    [int]$Port = 8010,
    # Prepare the environment only without launching the server (used by run_test.bat / install-gpu.bat).
    [switch]$EnsureOnly,
    # Force-reinstall torch (recovery path after GPU swap, driver update, or wrong build).
    [switch]$RepairTorch,
    # auto = detect from GPU driver; explicit values are manual overrides for recovery.
    [ValidateSet('auto','cpu','cu132','cu130','cu128','cu126','cu124','cu121','cu118')]
    [string]$TorchVariant = 'auto',
    [switch]$NoBrowser,
    # Open in a native window (WebView2) instead of a browser tab.
    [switch]$Desktop,
    # Never wait for keyboard input (for silent installs): exit immediately on failure and never kill running processes.
    [switch]$NoPrompt
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # PS 5.1 progress bars slow downloads dramatically
try { [Console]::OutputEncoding = [Text.Encoding]::UTF8 } catch {}
try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 } catch {}

# ---------- UI language detection and message catalog ----------

function Resolve-UiLang {
    param([string]$CultureName)
    if (-not $CultureName) {
        if ($env:OWNLENS_LANG) { $CultureName = $env:OWNLENS_LANG }
        else {
            try { $CultureName = [System.Globalization.CultureInfo]::CurrentUICulture.Name } catch { $CultureName = 'en' }
        }
    }
    $c = ([string]$CultureName).Trim().Replace('_', '-').ToLowerInvariant()
    if ($c -in @('zh-hant', 'zh-tw', 'zh-hk', 'zh-mo') -or $c.StartsWith('zh-hant-')) { return 'zh-Hant' }
    if ($c -in @('zh-hans', 'zh-cn', 'zh-sg', 'zh-my') -or $c.StartsWith('zh-hans-') -or $c -eq 'zh') { return 'zh-Hans' }
    if ($c.StartsWith('ja')) { return 'ja' }
    return 'en'
}

$script:UiLang = Resolve-UiLang

$script:Msg = @{
    uv_missing_hash = @{
        'en'      = 'Missing SHA-256 fingerprint for uv ({0}).'
        'zh-Hant' = '未設定 uv ({0}) 的 SHA-256 指紋。'
        'zh-Hans' = '未配置 uv ({0}) 的 SHA-256 指纹。'
        'ja'      = 'uv ({0}) の SHA-256 フィンガープリントが未設定です。'
    }
    uv_downloading = @{
        'en'      = 'Downloading installer uv {0} ({1})...'
        'zh-Hant' = '下載安裝器 uv {0} ({1})…'
        'zh-Hans' = '正在下载安装器 uv {0} ({1})…'
        'ja'      = 'インストーラー uv {0} ({1}) をダウンロード中…'
    }
    uv_hash_mismatch = @{
        'en'      = 'Downloaded uv hash mismatch (expected {0}, got {1}); setup aborted.'
        'zh-Hant' = '下載到的 uv 雜湊不符（預期 {0}，實際 {1}），已中止安裝。'
        'zh-Hans' = '下载的 uv 哈希值不匹配（预期 {0}，实际 {1}），已中止安装。'
        'ja'      = 'ダウンロードした uv のハッシュが一致しません（期待値 {0}、実際 {1}）。インストールを中止しました。'
    }
    uv_not_found_after_extract = @{
        'en'      = 'uv.exe was not found after extracting the archive.'
        'zh-Hant' = 'uv 解壓縮後找不到 uv.exe。'
        'zh-Hans' = 'uv 解压后找不到 uv.exe。'
        'ja'      = '展開後に uv.exe が見つかりませんでした。'
    }
    uv_ready = @{
        'en'      = 'uv is ready.'
        'zh-Hant' = 'uv 準備完成。'
        'zh-Hans' = 'uv 准备完成。'
        'ja'      = 'uv の準備が完了しました。'
    }
    vc_step = @{
        'en'      = 'Installing Microsoft Visual C++ Runtime'
        'zh-Hant' = '安裝 Microsoft Visual C++ 執行階段'
        'zh-Hans' = '安装 Microsoft Visual C++ 运行库'
        'ja'      = 'Microsoft Visual C++ ランタイムをインストール'
    }
    vc_needed = @{
        'en'      = 'PyTorch requires the Microsoft Visual C++ Runtime, which is missing or outdated on this PC.'
        'zh-Hant' = 'PyTorch 需要 Microsoft 的 Visual C++ 執行階段，這台電腦還沒有（或版本太舊）。'
        'zh-Hans' = 'PyTorch 需要 Microsoft Visual C++ 运行库，此电脑尚未安装或版本过旧。'
        'ja'      = 'PyTorch には Microsoft Visual C++ ランタイムが必要ですが、この PC にはないかバージョンが古いです。'
    }
    vc_uac_hint = @{
        'en'      = 'Windows will ask once for administrator permission (Publisher: Microsoft Corporation). Please click Yes.'
        'zh-Hant' = '接下來 Windows 會跳出一次「是否允許變更」的確認（發行者 Microsoft Corporation），請按「是」。'
        'zh-Hans' = '接下来 Windows 会弹出一次管理员权限确认（发布者 Microsoft Corporation），请点击「是」。'
        'ja'      = 'Windows の管理者確認プロンプト（発行元 Microsoft Corporation）が表示されます。「はい」をクリックしてください。'
    }
    vc_manual = @{
        'en'      = 'Please download and install {0} manually, then run again.'
        'zh-Hant' = '請手動下載安裝 {0} 後再執行一次。'
        'zh-Hans' = '请手动下载并安装 {0} 后再运行一次。'
        'ja'      = '{0} を手動でダウンロードしてインストールした後、再実行してください。'
    }
    vc_download_failed = @{
        'en'      = 'Failed to download Visual C++ Runtime: {0}. {1}'
        'zh-Hant' = '下載 Visual C++ 執行階段失敗：{0}。{1}'
        'zh-Hans' = '下载 Visual C++ 运行库失败：{0}。{1}'
        'ja'      = 'Visual C++ ランタイムのダウンロードに失敗しました：{0}。{1}'
    }
    vc_sig_invalid = @{
        'en'      = 'Downloaded vc_redist signature is invalid ({0}); aborted. {1}'
        'zh-Hant' = '下載到的 vc_redist 簽章不正確（{0}），已停止。{1}'
        'zh-Hans' = '下载的 vc_redist 数字签名无效（{0}），已中止。{1}'
        'ja'      = 'ダウンロードした vc_redist の署名が正しくありません（{0}）。中止しました。{1}'
    }
    vc_uac_denied = @{
        'en'      = 'Administrator permission was not granted to install Visual C++ Runtime. Run again and click Yes, or {0}'
        'zh-Hant' = '沒有取得管理員確認，無法安裝 Visual C++ 執行階段。再執行一次並在確認視窗按「是」，或 {0}'
        'zh-Hans' = '未获得管理员确认，无法安装 Visual C++ 运行库。请重新运行并在确认窗口点击「是」，或 {0}'
        'ja'      = '管理者権限の許可が得られなかったため、Visual C++ ランタイムをインストールできませんでした。再実行して「はい」を押すか、{0}'
    }
    vc_reboot_warn = @{
        'en'      = 'Visual C++ Runtime installed; Windows recommends a reboot later.'
        'zh-Hant' = 'Visual C++ 執行階段已安裝；Windows 建議之後重新開機一次。'
        'zh-Hans' = 'Visual C++ 运行库已安装；Windows 建议稍后重启电脑。'
        'ja'      = 'Visual C++ ランタイムをインストールしました。後で Windows の再起動をおすすめします。'
    }
    vc_install_failed = @{
        'en'      = 'Visual C++ Runtime installation failed (exit code {0}). {1}'
        'zh-Hant' = 'Visual C++ 執行階段安裝失敗（離開碼 {0}）。{1}'
        'zh-Hans' = 'Visual C++ 运行库安装失败（退出码 {0}）。{1}'
        'ja'      = 'Visual C++ ランタイムのインストールに失敗しました（終了コード {0}）。{1}'
    }
    vc_missing_after = @{
        'en'      = 'Visual C++ Runtime finished installing but could not be detected. {0}'
        'zh-Hant' = 'Visual C++ 執行階段裝完仍偵測不到。{0}'
        'zh-Hans' = 'Visual C++ 运行库安装完成后仍无法检测到。{0}'
        'ja'      = 'Visual C++ ランタイムのインストール後も検出できませんでした。{0}'
    }
    vc_ready = @{
        'en'      = 'Visual C++ Runtime is ready.'
        'zh-Hant' = 'Visual C++ 執行階段就緒。'
        'zh-Hans' = 'Visual C++ 运行库已就绪。'
        'ja'      = 'Visual C++ ランタイムの準備が完了しました。'
    }
    step1_venv = @{
        'en'      = '[1/4] Preparing Python environment'
        'zh-Hant' = '[1/4] 建立 Python 環境'
        'zh-Hans' = '[1/4] 创建 Python 环境'
        'ja'      = '[1/4] Python 環境を準備'
    }
    venv_create_what = @{
        'en'      = 'Create virtual environment'
        'zh-Hant' = '建立虛擬環境'
        'zh-Hans' = '创建虚拟环境'
        'ja'      = '仮想環境の作成'
    }
    venv_fallback_sys_py = @{
        'en'      = 'uv is unavailable; falling back to system Python (py -3).'
        'zh-Hant' = '沒有 uv，改用系統 Python（py -3）。'
        'zh-Hans' = '未找到 uv，改用系统 Python（py -3）。'
        'ja'      = 'uv が利用できないため、システムの Python（py -3）を使用します。'
    }
    venv_no_py_after = @{
        'en'      = 'python.exe was not found after creating .venv.'
        'zh-Hant' = '.venv 建立後找不到 python.exe。'
        'zh-Hans' = '创建 .venv 后找不到 python.exe。'
        'ja'      = '.venv の作成後に python.exe が見つかりませんでした。'
    }
    pyw_console_warn = @{
        'en'      = 'pythonw.exe is a console launcher and could not be replaced ({0}). Desktop window may open an extra console.'
        'zh-Hant' = 'pythonw.exe 是主控台版，沒能換掉（{0}）。桌面視窗會多一個終端機視窗。'
        'zh-Hans' = 'pythonw.exe 为控制台版本且未能替换（{0}）。桌面窗口可能会多出一个终端窗口。'
        'ja'      = 'pythonw.exe がコンソール版のため置換できませんでした（{0}）。デスクトップウィンドウに追加のコンソールが開く場合があります。'
    }
    in_use_title = @{
        'en'      = 'Another OwnLens window or background job is still running and must close before updating:'
        'zh-Hant' = '本程式還有其他視窗或背景工作正在執行，安裝前必須先關掉它們：'
        'zh-Hans' = '本程序仍有其他窗口或后台任务正在运行，安装前必须先关闭：'
        'ja'      = '別の OwnLens ウィンドウまたはバックグラウンドジョブが実行中のため、更新前に閉じる必要があります：'
    }
    in_use_lock_note = @{
        'en'      = '(Running processes lock files that need updating; installing over them would break the environment.)'
        'zh-Hant' = '（執行中的程式會鎖住要更新的檔案，硬裝會把環境弄壞）'
        'zh-Hans' = '（运行中的程序会锁定待更新的文件，强行安装会损坏环境）'
        'ja'      = '（実行中のプロセスがファイルをロックしているため、そのまま更新すると環境が破損します）'
    }
    in_use_opt_y = @{
        'en'      = 'Type Y and press Enter: let setup stop them and continue (active indexing resumes next launch)'
        'zh-Hant' = '輸入 Y 並按 Enter：由安裝程式結束它們後繼續（正在跑的索引會中斷，下次會接著跑）'
        'zh-Hans' = '输入 Y 并按 Enter：由安装程序结束它们后继续（正在运行的索引会中断，下次继续）'
        'ja'      = 'Y を入力して Enter：セットアップで終了して続行します（実行中のインデックスは次回再開）'
    }
    in_use_opt_enter = @{
        'en'      = 'Press Enter: cancel so you can close those windows yourself, then run again'
        'zh-Hant' = '直接按 Enter：取消，自己關掉那些視窗後再執行一次'
        'zh-Hans' = '直接按 Enter：取消，手动关闭那些窗口后再运行一次'
        'ja'      = 'そのまま Enter：キャンセルし、手動で閉じてから再実行してください'
    }
    in_use_prompt = @{
        'en'      = 'Stop running processes? (Y/N)'
        'zh-Hant' = '要結束它們嗎？(Y/N)'
        'zh-Hans' = '要结束它们吗？(Y/N)'
        'ja'      = '終了しますか？(Y/N)'
    }
    in_use_stopping = @{
        'en'      = 'Stopping PID {0}'
        'zh-Hant' = '結束 PID {0}'
        'zh-Hans' = '正在结束 PID {0}'
        'ja'      = 'PID {0} を終了中'
    }
    in_use_cancelled = @{
        'en'      = 'Cancelled: close running OwnLens windows (or end the python.exe processes listed above in Task Manager) and run again.'
        'zh-Hant' = '已取消：請先關掉正在執行本程式的視窗（或在工作管理員結束上面列出的 python.exe），再執行一次。'
        'zh-Hans' = '已取消：请先关闭正在运行本程序的窗口（或在任务管理器结束上方列出的 python.exe），再运行一次。'
        'ja'      = 'キャンセルされました：実行中の OwnLens ウィンドウ（または上記の python.exe）を閉じてから再実行してください。'
    }
    in_use_still_running = @{
        'en'      = 'Some processes could not be stopped (administrator rights may be required). Please reboot and run again.'
        'zh-Hant' = '有些程式結束不了（可能需要系統管理員權限）。請重新開機後再執行一次。'
        'zh-Hans' = '部分进程无法结束（可能需要管理员权限）。请重启电脑后再运行一次。'
        'ja'      = '一部のプロセスを終了できませんでした（管理者権限が必要な場合があります）。再起動後に再実行してください。'
    }
    removing_broken_dist = @{
        'en'      = 'Removing damaged package metadata {0}'
        'zh-Hant' = '移除損毀的安裝紀錄 {0}'
        'zh-Hans' = '正在移除损坏的安装记录 {0}'
        'ja'      = '破損したパッケージメタデータ {0} を削除中'
    }
    torch_broken = @{
        'en'      = 'PyTorch metadata is damaged (previous install or removal was interrupted); reinstalling.'
        'zh-Hant' = 'torch 的安裝紀錄損毀（上次安裝或移除中斷），重新安裝。'
        'zh-Hans' = 'torch 的安装记录损坏（上次安装或卸载被中断），正在重新安装。'
        'ja'      = 'torch のメタデータが破損しています（前回の処理が中断されたため再インストールします）。'
    }
    torch_already = @{
        'en'      = 'PyTorch is already installed ({0}); skipping.'
        'zh-Hant' = 'torch 已安裝（{0}），跳過。'
        'zh-Hans' = 'torch 已安装（{0}），跳过。'
        'ja'      = 'torch はすでにインストール済み（{0}）のためスキップします。'
    }
    step2_torch = @{
        'en'      = '[2/4] Installing PyTorch (auto-detecting CPU / NVIDIA GPU)'
        'zh-Hant' = '[2/4] 安裝 PyTorch（自動判斷 CPU / GPU 版本）'
        'zh-Hans' = '[2/4] 安装 PyTorch（自动检测 CPU / GPU 版本）'
        'ja'      = '[2/4] PyTorch をインストール（CPU / NVIDIA GPU を自動判定）'
    }
    torch_manual = @{
        'en'      = 'Using requested PyTorch variant: {0} (skipping GPU auto-detection).'
        'zh-Hant' = '手動指定 torch 版本：{0}（不看顯示卡偵測結果）。'
        'zh-Hans' = '手动指定 torch 版本：{0}（忽略显卡检测结果）。'
        'ja'      = '手動指定の torch バリアントを使用します：{0}（GPU 自動検出をスキップ）。'
    }
    torch_cpu = @{
        'en'      = 'No NVIDIA GPU detected -> installing CPU build of PyTorch.'
        'zh-Hant' = '沒有偵測到 NVIDIA 顯示卡 → 安裝 CPU 版。'
        'zh-Hans' = '未检测到 NVIDIA 显卡 → 安装 CPU 版本。'
        'ja'      = 'NVIDIA GPU が検出されなかったため、CPU 版をインストールします。'
    }
    torch_gpu_unknown = @{
        'en'      = 'NVIDIA driver detected, but max supported CUDA version could not be read.'
        'zh-Hant' = '偵測到 NVIDIA 驅動，但讀不出它最高支援的 CUDA 版本。'
        'zh-Hans' = '检测到 NVIDIA 驱动，但无法读取其最高支持的 CUDA 版本。'
        'ja'      = 'NVIDIA ドライバーを検出しましたが、対応 CUDA バージョンを読み取れませんでした。'
    }
    torch_gpu = @{
        'en'      = 'NVIDIA driver detected (supports up to CUDA {0}) -> installing GPU build of PyTorch.'
        'zh-Hant' = '偵測到 NVIDIA 驅動（最高支援 CUDA {0}）→ 安裝 GPU 版。'
        'zh-Hans' = '检测到 NVIDIA 驱动（最高支持 CUDA {0}）→ 安装 GPU 版本。'
        'ja'      = 'NVIDIA ドライバーを検出（最大 CUDA {0} 対応）→ GPU 版をインストールします。'
    }
    torch_gpu_note = @{
        'en'      = 'The GPU wheel bundles its own CUDA runtime; no separate CUDA Toolkit install is needed.'
        'zh-Hant' = 'GPU 版 wheel 自帶 CUDA runtime，不需要另外安裝 CUDA Toolkit。'
        'zh-Hans' = 'GPU 版 wheel 自带 CUDA runtime，无需单独安装 CUDA Toolkit。'
        'ja'      = 'GPU 版 wheel には CUDA ランタイムが同梱されているため、別途 CUDA Toolkit は不要です。'
    }
    torch_first_run_note = @{
        'en'      = 'First-time download (~1–2.5 GB) may take a few minutes depending on your connection...'
        'zh-Hant' = '第一次下載約 1–2.5 GB，視網路速度可能需要幾分鐘，請稍候…'
        'zh-Hans' = '首次下载约 1–2.5 GB，视网速可能需要几分钟，请稍候…'
        'ja'      = '初回ダウンロード（約 1〜2.5 GB）には回線速度により数分かかる場合があります…'
    }
    torch_install_what = @{
        'en'      = 'PyTorch installation'
        'zh-Hant' = 'PyTorch 安裝'
        'zh-Hans' = 'PyTorch 安装'
        'ja'      = 'PyTorch のインストール'
    }
    torch_install_what_var = @{
        'en'      = 'PyTorch installation ({0})'
        'zh-Hant' = 'PyTorch 安裝（{0}）'
        'zh-Hans' = 'PyTorch 安装（{0}）'
        'ja'      = 'PyTorch のインストール（{0}）'
    }
    lock_py_mismatch = @{
        'en'      = 'This environment uses Python {0}; {1} targets Python {2} -> installing version ranges from requirements.txt.'
        'zh-Hant' = '這個環境是 Python {0}，{1} 只適用於 Python {2} → 改照 requirements.txt 的版本範圍安裝。'
        'zh-Hans' = '当前环境为 Python {0}，{1} 仅适用于 Python {2} → 改按 requirements.txt 版本范围安装。'
        'ja'      = 'この環境は Python {0} ですが {1} は Python {2} 向けのため、requirements.txt の範囲指定でインストールします。'
    }
    step3_reqs = @{
        'en'      = '[3/4] Installing OwnLens packages'
        'zh-Hant' = '[3/4] 安裝其餘套件'
        'zh-Hans' = '[3/4] 安装其余依赖包'
        'ja'      = '[3/4] OwnLens の依存パッケージをインストール'
    }
    pkgs_install_what = @{
        'en'      = 'Package installation'
        'zh-Hant' = '套件安裝'
        'zh-Hans' = '依赖包安装'
        'ja'      = 'パッケージのインストール'
    }
    ort_gpu_skip_already = @{
        'en'      = 'Existing onnxruntime-gpu detected -> skipping CPU onnxruntime.'
        'zh-Hant' = '已有 onnxruntime-gpu → 不重裝 CPU 版 onnxruntime。'
        'zh-Hans' = '已有 onnxruntime-gpu → 不重装 CPU 版 onnxruntime。'
        'ja'      = '既存の onnxruntime-gpu を検出したため CPU 版はスキップします。'
    }
    lock_hash_mismatch = @{
        'en'      = 'Downloaded package hash did not match {0} (SHA-256); stopped for safety. A corporate or school proxy may be modifying downloads. Try another network and run again, or attach logs\install.log when reporting.'
        'zh-Hant' = '下載到的套件檔和 {0} 記錄的指紋（SHA256）不符，為了安全已停止安裝。常見原因是公司或學校網路的代理伺服器改動了檔案。請換一個網路再執行一次；仍然失敗請附上 logs\install.log 回報。'
        'zh-Hans' = '下载的依赖包与 {0} 记录的指纹（SHA256）不符，为安全起见已停止安装。常见原因是公司或学校代理修改了文件。请更换网络后重试，若仍失败请附上 logs\install.log 反馈。'
        'ja'      = 'ダウンロードしたパッケージのハッシュが {0}（SHA-256）と一致しないため安全のため中止しました。企業・学校等のプロキシが通信を書き換えている可能性があります。別のネットワークで再実行するか、logs\install.log を添えてご報告ください。'
    }
    lock_fallback_warn = @{
        'en'      = 'Could not resolve locked versions in {0} alongside PyTorch ({1}); retrying with version ranges from requirements.txt.'
        'zh-Hant' = '照 {0} 的鎖定版本裝不起來（最常見的原因是和這台電腦的 PyTorch {1} 衝突，詳情見上方訊息），改照 requirements.txt 的版本範圍再試一次。'
        'zh-Hans' = '按 {0} 的锁定版本无法解析依赖（通常是因为与本机的 PyTorch {1} 冲突，详情见上方日志），改按 requirements.txt 版本范围重试。'
        'ja'      = '{0} の固定バージョンで解決できませんでした（PyTorch {1} との競合など）。requirements.txt の範囲指定で再試行します。'
    }
    ort_no_nv = @{
        'en'      = 'No NVIDIA GPU detected -> keeping CPU onnxruntime.'
        'zh-Hant' = '沒有偵測到 NVIDIA 顯示卡 → onnxruntime 維持 CPU 版。'
        'zh-Hans' = '未检测到 NVIDIA 显卡 → onnxruntime 保持 CPU 版本。'
        'ja'      = 'NVIDIA GPU が検出されないため CPU 版 onnxruntime を維持します。'
    }
    ort_cpu_torch = @{
        'en'      = 'PyTorch is CPU-only -> keeping CPU onnxruntime.'
        'zh-Hant' = 'torch 是 CPU 版 → onnxruntime 維持 CPU 版。'
        'zh-Hans' = 'torch 为 CPU 版本 → onnxruntime 保持 CPU 版本。'
        'ja'      = 'PyTorch が CPU 版のため CPU 版 onnxruntime を維持します。'
    }
    ort_already_gpu = @{
        'en'      = 'onnxruntime-gpu is already installed; skipping.'
        'zh-Hant' = 'onnxruntime 已是 GPU 版，跳過。'
        'zh-Hans' = 'onnxruntime 已是 GPU 版本，跳过。'
        'ja'      = 'onnxruntime-gpu はすでにインストール済みのためスキップします。'
    }
    ort_unsupported_cuda = @{
        'en'      = 'PyTorch uses CUDA {0}, which has no matching onnxruntime-gpu build -> keeping CPU onnxruntime.'
        'zh-Hant' = 'torch 是 CUDA {0}，沒有對應的 onnxruntime GPU 版 → 維持 CPU 版。'
        'zh-Hans' = 'torch 为 CUDA {0}，没有匹配的 onnxruntime GPU 版本 → 保持 CPU 版本。'
        'ja'      = 'PyTorch の CUDA {0} に対応する onnxruntime-gpu がないため CPU 版を維持します。'
    }
    step4_ort_gpu = @{
        'en'      = '[4/4] Installing GPU ONNX Runtime ({0}, matching PyTorch CUDA {1})'
        'zh-Hant' = '[4/4] 安裝 GPU 版 onnxruntime（{0}，配合 torch CUDA {1}）'
        'zh-Hans' = '[4/4] 安装 GPU 版 onnxruntime（{0}，匹配 torch CUDA {1}）'
        'ja'      = '[4/4] GPU 版 onnxruntime をインストール（{0}、torch CUDA {1} に対応）'
    }
    step4_verify = @{
        'en'      = '[4/4] Verifying installation'
        'zh-Hant' = '[4/4] 驗證安裝環境'
        'zh-Hans' = '[4/4] 验证安装环境'
        'ja'      = '[4/4] インストール環境を検証'
    }
    ort_uninstall_what = @{
        'en'      = 'Remove onnxruntime'
        'zh-Hant' = '移除 onnxruntime'
        'zh-Hans' = '卸载 onnxruntime'
        'ja'      = 'onnxruntime の削除'
    }
    ort_install_what = @{
        'en'      = 'onnxruntime-gpu installation'
        'zh-Hant' = 'onnxruntime-gpu 安裝'
        'zh-Hans' = 'onnxruntime-gpu 安装'
        'ja'      = 'onnxruntime-gpu のインストール'
    }
    ort_restore_what = @{
        'en'      = 'Restore CPU onnxruntime'
        'zh-Hant' = '還原 CPU 版 onnxruntime'
        'zh-Hans' = '恢复 CPU 版 onnxruntime'
        'ja'      = 'CPU 版 onnxruntime の復元'
    }
    ort_failed_fallback = @{
        'en'      = 'onnxruntime-gpu installation failed; falling back to CPU: {0}'
        'zh-Hant' = 'GPU 版 onnxruntime 安裝失敗，改回 CPU 版：{0}'
        'zh-Hans' = 'GPU 版 onnxruntime 安装失败，已回退至 CPU 版：{0}'
        'ja'      = 'GPU 版 onnxruntime のインストールに失敗したため CPU 版に戻します：{0}'
    }
    ort_gpu_ready = @{
        'en'      = 'onnxruntime-gpu is ready.'
        'zh-Hant' = 'onnxruntime GPU 版就緒。'
        'zh-Hans' = 'onnxruntime GPU 版已就绪。'
        'ja'      = 'onnxruntime-gpu の準備が完了しました。'
    }
    ort_gpu_cpu_fallback = @{
        'en'      = 'onnxruntime-gpu installed, but CUDA is unavailable (outdated driver?) — falling back to CPU.'
        'zh-Hant' = 'onnxruntime GPU 版裝好了但 CUDA 不可用（驅動過舊？）— 仍會用 CPU 執行。'
        'zh-Hans' = 'onnxruntime GPU 版已安装但 CUDA 不可用（驱动过旧？）— 仍会使用 CPU 运行。'
        'ja'      = 'onnxruntime-gpu はインストールされましたが CUDA を利用できません（古いドライバー？）— CPU で実行します。'
    }
    import_failed = @{
        'en'      = 'Failed to import {0}:'
        'zh-Hant' = '匯入 {0} 失敗：'
        'zh-Hans' = '导入 {0} 失败：'
        'ja'      = '{0} のインポートに失敗しました：'
    }
    env_ready_summary = @{
        'en'      = 'Environment ready: Python {0} / torch {1} (CUDA build: {2}, available: {3})'
        'zh-Hant' = '環境就緒：Python {0} / torch {1}（CUDA build: {2}，可用：{3}）'
        'zh-Hans' = '环境就绪：Python {0} / torch {1}（CUDA build: {2}，可用：{3}）'
        'ja'      = '環境の準備完了：Python {0} / torch {1}（CUDA ビルド: {2}、利用可能: {3}）'
    }
    cuda_driver_old = @{
        'en'      = 'GPU PyTorch is installed, but CUDA is currently unavailable — likely an outdated NVIDIA driver. Update your driver and try again; CPU execution still works.'
        'zh-Hant' = '裝的是 GPU 版 torch，但目前無法使用 CUDA — 多半是顯示卡驅動過舊，請更新 NVIDIA 驅動後再試。程式仍可用 CPU 執行。'
        'zh-Hans' = '当前安装的是 GPU 版 torch，但暂时无法使用 CUDA — 通常是显卡驱动过旧，请更新 NVIDIA 驱动后重试。程序仍可通过 CPU 运行。'
        'ja'      = 'GPU 版 torch がインストールされていますが CUDA を利用できません（NVIDIA ドライバーが古い可能性があります）。CPU での実行は可能です。'
    }
    uv_download_failed = @{
        'en'      = 'Failed to download uv: {0}'
        'zh-Hant' = '下載 uv 失敗：{0}'
        'zh-Hans' = '下载 uv 失败：{0}'
        'ja'      = 'uv のダウンロードに失敗しました：{0}'
    }
    no_uv_no_python = @{
        'en'      = "Could not download the installer, and Python is not installed on this PC.`nPlease choose one option and run again:`n  1. Check your network / firewall (must reach github.com)`n  2. Install Python 3.12 from https://www.python.org/downloads/"
        'zh-Hant' = "無法下載安裝器，而且這台電腦沒有安裝 Python。`n請二選一後重新執行：`n  1. 檢查網路 / 防火牆（需要能連上 github.com）`n  2. 到 https://www.python.org/downloads/ 安裝 Python 3.12"
        'zh-Hans' = "无法下载安装器，且此电脑未安装 Python。`n请二选一后重新运行：`n  1. 检查网络 / 防火墙（需要能访问 github.com）`n  2. 前往 https://www.python.org/downloads/ 安装 Python 3.12"
        'ja'      = "インストーラーをダウンロードできず、この PC に Python もありません。`n次のいずれかを行ってから再実行してください：`n  1. ネットワーク／ファイアウォールを確認する（github.com への接続が必要）`n  2. https://www.python.org/downloads/ から Python 3.12 をインストールする"
    }
    fallback_sys_py = @{
        'en'      = 'Continuing with system Python.'
        'zh-Hant' = '改用系統既有的 Python 繼續。'
        'zh-Hans' = '改用系统现有的 Python 继续。'
        'ja'      = 'システムにインストール済みの Python を使用して続行します。'
    }
    imports_failed_throw = @{
        'en'      = 'Packages installed, but import verification failed. Please attach logs\install.log when reporting.'
        'zh-Hant' = '套件安裝完成，但匯入測試失敗。請把 logs\install.log 附上回報。'
        'zh-Hans' = '依赖包安装完成，但导入测试失败。请附上 logs\install.log 反馈。'
        'ja'      = 'パッケージはインストールされましたが、インポート検証に失敗しました。logs\install.log を添付してご報告ください。'
    }
    native_cmd_failed = @{
        'en'      = '{0} failed (exit code {1}). See logs\install.log for details.'
        'zh-Hant' = '{0} 失敗（離開碼 {1}）。詳情見 logs\install.log'
        'zh-Hans' = '{0} 失败（退出码 {1}）。详情见 logs\install.log'
        'ja'      = '{0} に失敗しました（終了コード {1}）。詳細は logs\install.log をご確認ください。'
    }
    port_exhausted = @{
        'en'      = 'All 400 ports starting from {0} are reserved or occupied. Specify another port with: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
        'zh-Hant' = '從連接埠 {0} 起算 400 個埠全都被系統保留或占用。請用 -Port 指定其他範圍的埠，例如：powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
        'zh-Hans' = '从端口 {0} 起的 400 个端口均已被系统保留或占用。请用 -Port 指定其他端口，例如：powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
        'ja'      = 'ポート {0} から 400 個すべてのポートが予約済みまたは使用中です。別のポートを指定してください：powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
    }
    desktop_opened = @{
        'en'      = 'Desktop window opened (logs: logs\desktop.log, logs\server.log).'
        'zh-Hant' = '程式視窗已開啟（日誌：logs\desktop.log、logs\server.log）。'
        'zh-Hans' = '桌面窗口已打开（日志：logs\desktop.log、logs\server.log）。'
        'ja'      = 'デスクトップウィンドウを開きました（ログ：logs\desktop.log、logs\server.log）。'
    }
    ensure_done = @{
        'en'      = 'Environment setup complete.'
        'zh-Hant' = '環境準備完成。'
        'zh-Hans' = '环境准备完成。'
        'ja'      = '環境のセットアップが完了しました。'
    }
    no_webview2 = @{
        'en'      = 'Microsoft Edge WebView2 is unavailable on this PC; opening in your browser instead.'
        'zh-Hant' = '這台電腦沒有可用的 WebView2，改用瀏覽器開啟。'
        'zh-Hans' = '此电脑未检测到可用的 WebView2，改为使用浏览器打开。'
        'ja'      = 'この PC では WebView2 を利用できないため、ブラウザで開きます。'
    }
    already_running = @{
        'en'      = 'An OwnLens instance is already running on port {0}; attaching to it instead of starting a second one.'
        'zh-Hant' = '已經有一個 OwnLens 開在連接埠 {0}，不再啟動第二個。'
        'zh-Hans' = '已有一个 OwnLens 实例运行在端口 {0}，不再启动第二个。'
        'ja'      = 'OwnLens はすでにポート {0} で起動しているため、既存のインスタンスに接続します。'
    }
    port_reassigned = @{
        'en'      = 'Port {0} is unavailable (reserved by Windows Hyper-V/WSL2/Docker or occupied); using port {1} instead.'
        'zh-Hant' = '連接埠 {0} 無法使用（多半落在 Windows 系統保留範圍，或已被其他程式占用），自動改用 {1}。'
        'zh-Hans' = '端口 {0} 不可用（可能处于 Windows 系统保留范围或已被占用），自动改用 {1}。'
        'ja'      = 'ポート {0} は使用できないため（Windows の予約範囲または使用中）、ポート {1} を使用します。'
    }
    port_occupied = @{
        'en'      = 'Port {0} is occupied by another program (not OwnLens). Close that program or specify another port: powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
        'zh-Hant' = '連接埠 {0} 被其他程式占用（回應的不是本程式）。請關掉占用的程式，或用 -Port 指定另一個埠，例如：powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
        'zh-Hans' = '端口 {0} 被其他程序占用（并非 OwnLens）。请关闭占用程序，或用 -Port 指定其他端口，例如：powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
        'ja'      = 'ポート {0} は他のプログラムに使用されています。そのプログラムを終了するか、別のポートを指定してください：powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Port 9010'
    }
    starting_local = @{
        'en'      = 'Starting OwnLens... {0} will open automatically when ready.'
        'zh-Hant' = '啟動中… 準備好會自動開啟 {0}'
        'zh-Hans' = '启动中… 就绪后将自动打开 {0}'
        'ja'      = '起動中… 準備ができ次第 {0} が自動的に開きます。'
    }
    close_window_stop = @{
        'en'      = 'Close this window to stop the server.'
        'zh-Hant' = '關閉這個視窗即可停止服務。'
        'zh-Hans' = '关闭此窗口即可停止服务。'
        'ja'      = 'このウィンドウを閉じるとサーバーが停止します。'
    }
    server_exited = @{
        'en'      = 'Server exited with code {0}.'
        'zh-Hant' = '伺服器結束，離開碼 {0}。'
        'zh-Hans' = '服务器已退出，退出码 {0}。'
        'ja'      = 'サーバーが終了しました（終了コード {0}）。'
    }
    press_enter_close = @{
        'en'      = 'Press Enter to close'
        'zh-Hant' = '按 Enter 關閉'
        'zh-Hans' = '按 Enter 关闭'
        'ja'      = 'Enter キーを押して閉じます'
    }
    fatal_title = @{
        'en'      = 'Setup or launch failed'
        'zh-Hant' = '安裝或啟動失敗'
        'zh-Hans' = '安装或启动失败'
        'ja'      = 'セットアップまたは起動に失敗しました'
    }
    fatal_log = @{
        'en'      = 'Full log: {0}'
        'zh-Hant' = '完整紀錄：{0}'
        'zh-Hans' = '完整日志：{0}'
        'ja'      = '詳細ログ：{0}'
    }
    fatal_causes = @{
        'en'      = 'Please attach this file when reporting an issue. Common causes: dropped connection, firewall/proxy blocking downloads, or low disk space.'
        'zh-Hant' = '回報問題時請附上這個檔案。常見原因：網路中斷、防火牆擋住下載、磁碟空間不足。'
        'zh-Hans' = '反馈问题时请附上此文件。常见原因：网络中断、防火墙拦截下载或磁盘空间不足。'
        'ja'      = '問題を報告する際はこのファイルを添付してください。主な原因：通信切断、ファイアウォール／プロキシによるブロック、空き容量不足。'
    }
    fatal_reinstall = @{
        'en'      = 'To perform a clean reinstall: delete the .venv folder and run run.bat again.'
        'zh-Hant' = '想整個重裝：刪掉 .venv 資料夾後再執行一次 run.bat。'
        'zh-Hans' = '如需彻底重装：删除 .venv 文件夹后重新运行 run.bat。'
        'ja'      = 'クリーン再インストールするには、.venv フォルダを削除して run.bat を再実行してください。'
    }
}

function T {
    param(
        [Parameter(Mandatory=$true)][string]$Key,
        [object[]]$Args = @()
    )
    $entry = $script:Msg[$Key]
    if (-not $entry) { return $Key }
    $tmpl = $entry[$script:UiLang]
    if (-not $tmpl) { $tmpl = $entry['en'] }
    if ($null -ne $Args -and $Args.Count -gt 0) { return ($tmpl -f $Args) }
    return $tmpl
}

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

# Always pass relative paths to cmd.exe: absolute paths with spaces
# (e.g. "local image search") are brittle to quote correctly.
$VenvPy   = '.venv\Scripts\python.exe'
$UvLocal  = '.uv\uv.exe'
$StampAbs = Join-Path $Root '.venv\.lis-install-stamp'
$LogDir   = Join-Path $Root 'logs'
$LogFile  = Join-Path $LogDir 'install.log'
$PythonVersion = '3.12'   # Downloaded by uv on fresh installs: prebuilt wheels exist for torch/onnxruntime
# Exact versions + SHA-256 compiled from requirements.txt (+ requirements-dev.txt)
# for Windows + Python $PythonVersion. Used as constraints only (never adds/removes packages).
# See CONTRIBUTING.md to regenerate; tests/test_requirements_lock.py keeps both in sync.
$LockFile      = 'requirements.lock'
$StampSchema   = 'v3'   # v2: added onnxruntime-gpu step; v3: install using requirements.lock

if (-not (Test-Path $LogDir)) { New-Item -ItemType Directory -Path $LogDir | Out-Null }

function Write-Log {
    param([string]$Message, [string]$Level = 'INFO')
    $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    try { Add-Content -Path $LogFile -Value ("$stamp [$Level] $Message") -Encoding utf8 } catch {}
    switch ($Level) {
        'ERROR' { Write-Host $Message -ForegroundColor Red }
        'WARN'  { Write-Host $Message -ForegroundColor Yellow }
        'OK'    { Write-Host $Message -ForegroundColor Green }
        'STEP'  { Write-Host ''; Write-Host "== $Message" -ForegroundColor Cyan }
        'DEBUG' { }
        default { Write-Host $Message }
    }
}

<#
  Run external commands via cmd.exe and merge stderr with 2>&1 in cmd.
  In PowerShell 5.1, redirecting 2>&1 directly on a native executable wraps
  every stderr line in ErrorRecord(NativeCommandError); pip/uv log progress to
  stderr, flooding the screen in red and flipping $?. Merging in cmd keeps it plain text.
#>
function Invoke-Native {
    param(
        [Parameter(Mandatory=$true)][string]$Exe,
        [string[]]$Arguments = @(),
        [Parameter(Mandatory=$true)][string]$What,
        [switch]$AllowFailure
    )
    $quoted = @($Arguments | ForEach-Object {
        if ($_ -eq '' -or $_ -match '[\s"&|<>^(),;]') {
            $escaped = $_ -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1'
            '"' + $escaped + '"'
        } else { $_ }
    })
    $line = '"' + $Exe + '" ' + ($quoted -join ' ')
    Write-Log "> $line" 'DEBUG'
    # Also capture output in $script:NativeOutput so callers can inspect failure causes.
    $collected = New-Object System.Collections.Generic.List[string]
    & cmd.exe /c "$line 2>&1" | ForEach-Object {
        $text = [string]$_
        $collected.Add($text)
        Write-Host $text
        try { Add-Content -Path $LogFile -Value $text -Encoding utf8 } catch {}
    }
    $code = $LASTEXITCODE
    $script:NativeOutput = $collected -join "`n"
    if ($code -ne 0 -and -not $AllowFailure) { throw (T 'native_cmd_failed' @($What, $code)) }
    return $code
}

# Inline Python code must not contain double quotes: PowerShell 5.1 does not
# escape embedded double quotes when invoking native executables, turning
# m.version("onnxruntime-gpu") into a NameError and returning $null silently.
# Use ''x'' (PowerShell single-quote escaping) for string literals.
function Invoke-VenvPython {
    param([string]$Code)
    if ($Code.Contains('"')) { throw "Invoke-VenvPython code must not contain double quotes: $Code" }
    # Under $ErrorActionPreference = 'Stop', redirected stderr from a native command
    # raises NativeCommandError in PS 5.1; temporarily relax and check $LASTEXITCODE.
    $prev = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $out = & $VenvPy -c $Code 2>$null
        if ($LASTEXITCODE -ne 0) { return $null }
        return ($out | Select-Object -Last 1)
    } catch {
        return $null
    } finally {
        $ErrorActionPreference = $prev
    }
}

# ---------- uv ----------

function Find-Uv {
    if (Test-Path $UvLocal) { return $UvLocal }
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

$UvVersion = '0.12.0'
$UvSha256  = @{
    'x86_64'  = '68200e25de594df92387186bbfb9d9df606ec1d87efaa0ae0c7f690970e53db6'
    'aarch64' = '60c12dc34a8ff0269d7744a3a94506fa8f140618a82194b7bf7834fa789a765b'
}

function Install-Uv {
    <# uv is a single binary: no admin rights needed and does not touch PATH.
       Installed inside .uv\ so removing the project leaves nothing behind.
       Version-pinned and SHA-256 verified against unexpected updates or tampering. #>
    $arch = 'x86_64'
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') { $arch = 'aarch64' }
    $expectedHash = $UvSha256[$arch]
    if (-not $expectedHash) { throw (T 'uv_missing_hash' @($arch)) }
    $url = "https://github.com/astral-sh/uv/releases/download/$UvVersion/uv-$arch-pc-windows-msvc.zip"
    $zip = Join-Path $env:TEMP ('uv-' + [Guid]::NewGuid().ToString('N') + '.zip')
    Write-Log (T 'uv_downloading' @($UvVersion, $arch)) 'INFO'
    Write-Log "Source: $url" 'DEBUG'
    try {
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
        $actualHash = (Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actualHash -ne $expectedHash.ToLowerInvariant()) {
            throw (T 'uv_hash_mismatch' @($expectedHash, $actualHash))
        }
        if (Test-Path '.uv') { Remove-Item '.uv' -Recurse -Force }
        Expand-Archive -Path $zip -DestinationPath '.uv' -Force
    } finally {
        Remove-Item $zip -Force -ErrorAction SilentlyContinue
    }
    if (-not (Test-Path $UvLocal)) { throw (T 'uv_not_found_after_extract') }
    Write-Log (T 'uv_ready') 'OK'
    return $UvLocal
}

# ---------- Visual C++ Runtime ----------

# torch 2.x and onnxruntime are built with VS 2022; older msvcp140.dll (e.g. 14.0) lacks entry points.
$VcMinVersion = [version]'14.40'

function Get-VcArch {
    if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64' -or $env:PROCESSOR_ARCHITEW6432 -eq 'ARM64') { return 'arm64' }
    return 'x64'
}

function Test-VcRuntime {
    <# Clean Windows lacks msvcp140.dll (uv's Python bundles only vcruntime140*.dll),
       causing WinError 126 on torch's c10.dll. Check registry keys written by the
       official installer first, then fall back to System32 DLL file versions. #>
    $arch = Get-VcArch
    foreach ($k in "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\$arch",
                   "HKLM:\SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\$arch") {
        try {
            $v = Get-ItemProperty $k -ErrorAction Stop
            if ($v.Installed -eq 1 -and [version]"$($v.Major).$($v.Minor)" -ge $VcMinVersion) { return $true }
        } catch {}
    }
    $sys = Join-Path $env:SystemRoot 'System32'
    foreach ($dll in 'msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll') {
        $f = Join-Path $sys $dll
        if (-not (Test-Path $f)) { return $false }
        $fv = (Get-Item $f).VersionInfo
        if ([version]"$($fv.FileMajorPart).$($fv.FileMinorPart)" -lt $VcMinVersion) { return $false }
    }
    return $true
}

function Install-VcRuntime {
    if (Test-VcRuntime) { return }
    $arch = Get-VcArch
    Write-Log (T 'vc_step') 'STEP'
    Write-Log (T 'vc_needed') 'INFO'
    Write-Log (T 'vc_uac_hint') 'WARN'
    $url = "https://aka.ms/vs/17/release/vc_redist.$arch.exe"
    $exe = Join-Path $env:TEMP ('vc_redist-' + [Guid]::NewGuid().ToString('N') + '.exe')
    $manual = T 'vc_manual' @($url)
    try {
        Write-Log "Source: $url" 'DEBUG'
        try { Invoke-WebRequest -Uri $url -OutFile $exe -UseBasicParsing }
        catch { throw (T 'vc_download_failed' @($_.Exception.Message, $manual)) }
        # Verify the Authenticode signature before executing the downloaded installer elevated.
        $sig = Get-AuthenticodeSignature $exe
        if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'O=Microsoft Corporation') {
            throw (T 'vc_sig_invalid' @($sig.Status, $manual))
        }
        try {
            $p = Start-Process -FilePath $exe -ArgumentList '/install', '/quiet', '/norestart' -Verb RunAs -Wait -PassThru
        } catch {
            # User declined UAC: Win32 error 1223 (ERROR_CANCELLED).
            throw (T 'vc_uac_denied' @($manual))
        }
        # 0 = ok, 1638 = newer version already installed, 3010/1641 = ok (reboot recommended)
        switch ($p.ExitCode) {
            0       { }
            1638    { }
            { $_ -in 3010, 1641 } { Write-Log (T 'vc_reboot_warn') 'WARN' }
            default { throw (T 'vc_install_failed' @($p.ExitCode, $manual)) }
        }
    } finally {
        Remove-Item $exe -Force -ErrorAction SilentlyContinue
    }
    if (-not (Test-VcRuntime)) { throw (T 'vc_missing_after' @($manual)) }
    Write-Log (T 'vc_ready') 'OK'
}

# ---------- GPU (keep standalone for tests/test_setup_cuda_version.py) ----------

function ConvertFrom-SmiCudaVersion {
    <# Parse the highest CUDA version supported by the driver from the nvidia-smi header; returns 0.0 if unreadable.
       Older drivers print "Driver Version: 572.16   CUDA Version: 12.8";
       newer drivers print "KMD Version: 610.88   CUDA UMD Version: 13.3" (observed on 610.88).
       Match only CUDA-prefixed fields: KMD/Driver Version is the driver build, which would pick the wrong wheel.
       nvidia-smi --query-gpu has no CUDA version field (and -q -x renamed it too), so parse the header. #>
    param([string]$Text)
    $m = [regex]::Match($Text, '\bCUDA\s+(?:UMD\s+)?Version:\s*([0-9]+)\.([0-9]+)')
    if ($m.Success) { return [double]('{0}.{1}' -f $m.Groups[1].Value, $m.Groups[2].Value) }
    return 0.0
}

function Get-DriverCudaVersion {
    <# The CUDA version in nvidia-smi is the driver's maximum supported version,
       not an installed CUDA Toolkit — torch wheels bundle their own runtime.
       Returns $null if no NVIDIA GPU is present; 0.0 if present but version unreadable. #>
    $exe = 'nvidia-smi'
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
        $fallback = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
        if (-not (Test-Path $fallback)) { return $null }
        $exe = $fallback
    }
    try {
        $out = & cmd.exe /c "`"$exe`" 2>&1"
        if ($LASTEXITCODE -ne 0) { return $null }
        # nvidia-smi succeeded but version could not be parsed: still treat as NVIDIA GPU present.
        return (ConvertFrom-SmiCudaVersion -Text ($out -join "`n"))
    } catch { return $null }
}

function Resolve-TorchVariant {
    <# Fallback only when uv is unavailable; with uv, --torch-backend=auto uses
       uv's upstream compatibility table instead of hardcoding it here. #>
    $cuda = Get-DriverCudaVersion
    if ($null -eq $cuda) { return 'cpu' }
    if ($cuda -ge 13.2) { return 'cu132' }
    if ($cuda -ge 13.0) { return 'cu130' }
    if ($cuda -ge 12.8) { return 'cu128' }
    if ($cuda -ge 12.6) { return 'cu126' }
    if ($cuda -ge 12.4) { return 'cu124' }
    if ($cuda -ge 12.1) { return 'cu121' }
    if ($cuda -ge 11.8) { return 'cu118' }
    return 'cpu'
}

# ---------- Install steps ----------

function Get-ExpectedStamp {
    # Include requirements.lock so lockfile-only updates also trigger a reinstall.
    $hashes = @('requirements.txt', $LockFile) | Where-Object { Test-Path $_ } |
        ForEach-Object { (Get-FileHash -Path $_ -Algorithm SHA256).Hash }
    return "$StampSchema|$($hashes -join '|')"
}

function Test-EnvReady {
    if (-not (Test-Path $VenvPy)) { return $false }
    if (-not (Test-Path $StampAbs)) { return $false }
    $first = (Get-Content -Path $StampAbs -TotalCount 1)
    if ($null -eq $first) { return $false }
    return ($first.Trim() -eq (Get-ExpectedStamp))
}

function New-Venv {
    param([string]$Uv)
    Write-Log (T 'step1_venv') 'STEP'
    if ($Uv) {
        # uv downloads $PythonVersion automatically when no local Python matches,
        # so users do not need Python pre-installed.
        Invoke-Native -Exe $Uv -Arguments @('venv', '--python', $PythonVersion, '.venv') -What (T 'venv_create_what') | Out-Null
    } else {
        Write-Log (T 'venv_fallback_sys_py') 'WARN'
        Invoke-Native -Exe 'py' -Arguments @('-3', '-m', 'venv', '.venv') -What (T 'venv_create_what') | Out-Null
    }
    if (-not (Test-Path $VenvPy)) { throw (T 'venv_no_py_after') }
    Repair-VenvGuiLauncher
}

function Get-PeSubsystem {
    <# 2 = GUI (no console), 3 = console (PE optional header Subsystem field). #>
    param([string]$Path)
    $b = [IO.File]::ReadAllBytes($Path)
    $pe = [BitConverter]::ToInt32($b, 0x3C)
    return [BitConverter]::ToUInt16($b, $pe + 24 + 68)
}

function Repair-VenvGuiLauncher {
    <# In uv 0.12, pythonw.exe in .venv is the same console shim as python.exe
       and forwards to python.exe: launching the desktop window flashes an extra
       terminal and suppresses file logging. Replace it with CPython's own venv
       GUI launcher (which reads pyvenv.cfg the same way). #>
    $pyw = Join-Path $Root '.venv\Scripts\pythonw.exe'
    $cfg = Join-Path $Root '.venv\pyvenv.cfg'
    if (-not (Test-Path -LiteralPath $pyw) -or -not (Test-Path -LiteralPath $cfg)) { return }
    try {
        if ((Get-PeSubsystem $pyw) -eq 2) { return }
        $cfgPath = (Resolve-Path -LiteralPath $cfg).ProviderPath
        $homeLine = [IO.File]::ReadAllLines($cfgPath, [Text.Encoding]::UTF8) | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
        if (-not $homeLine) { throw 'pyvenv.cfg missing home' }
        $pyHome = ($homeLine -split '=', 2)[1].Trim()
        $gui = Join-Path $pyHome 'Lib\venv\scripts\nt\pythonw.exe'
        if (-not (Test-Path -LiteralPath $gui)) { throw "missing $gui" }
        Copy-Item -LiteralPath $gui -Destination $pyw -Force
        Write-Log "Replaced pythonw.exe with GUI launcher ($gui)" 'DEBUG'
    } catch {
        Write-Log (T 'pyw_console_warn' @($_.Exception.Message)) 'WARN'
    }
}

function Get-VenvProcesses {
    <# Python processes currently using this .venv (another server or background index).
       On Windows their loaded .pyd/.dll files are locked, so installing over them
       replaces only half the files (broken torch metadata, mixed onnxruntime DLLs).
       For uv-managed venvs, .venv\Scripts\python.exe is a trampoline that spawns
       %APPDATA%\uv\python\...\python.exe without .venv\ in its path or args, so
       expand the matched PID set across ParentProcessId descendants as well. #>
    $venvDir = (Join-Path $Root '.venv\').ToLowerInvariant()
    try {
        $all = @(Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe'" -ErrorAction Stop |
            Select-Object ProcessId, ParentProcessId, Name, ExecutablePath, CommandLine)
        $matched = @{}
        $result = New-Object 'System.Collections.Generic.List[object]'
        foreach ($p in $all) {
            if ($null -eq $p.ProcessId) { continue }
            $pidInt = [int]$p.ProcessId
            $exeMatch = $p.ExecutablePath -and ([string]$p.ExecutablePath).ToLowerInvariant().StartsWith($venvDir)
            $cmdMatch = $p.CommandLine -and ([string]$p.CommandLine).ToLowerInvariant().Contains($venvDir)
            if (($exeMatch -or $cmdMatch) -and -not $matched.ContainsKey($pidInt)) {
                $matched[$pidInt] = $true
                $result.Add($p)
            }
        }
        do {
            $added = $false
            foreach ($p in $all) {
                if ($null -eq $p.ProcessId -or $null -eq $p.ParentProcessId) { continue }
                $pidInt = [int]$p.ProcessId
                $ppidInt = [int]$p.ParentProcessId
                if ($ppidInt -gt 0 -and -not $matched.ContainsKey($pidInt) -and $matched.ContainsKey($ppidInt)) {
                    $matched[$pidInt] = $true
                    $result.Add($p)
                    $added = $true
                }
            }
        } while ($added)
        return @($result.ToArray())
    } catch {
        return @()
    }
}

function Assert-VenvNotInUse {
    $procs = @(Get-VenvProcesses)
    if ($procs.Count -eq 0) { return }
    Write-Host ''
    Write-Log (T 'in_use_title') 'WARN'
    Write-Log (T 'in_use_lock_note') 'WARN'
    foreach ($p in $procs) {
        $cmd = [string]$p.CommandLine
        if ($cmd.Length -gt 140) { $cmd = $cmd.Substring(0, 140) + '…' }
        Write-Log ("  PID {0}  {1}" -f $p.ProcessId, $cmd) 'WARN'
    }
    Write-Host ''
    Write-Host (T 'in_use_opt_y') -ForegroundColor Yellow
    Write-Host (T 'in_use_opt_enter') -ForegroundColor Yellow
    $answer = ''
    if (-not $NoPrompt) { try { $answer = Read-Host (T 'in_use_prompt') } catch {} }
    if ($answer -notmatch '^\s*[yY]') {
        throw (T 'in_use_cancelled')
    }
    foreach ($p in $procs) {
        Write-Log (T 'in_use_stopping' @($p.ProcessId)) 'INFO'
        try { Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop } catch {}
    }
    for ($i = 0; $i -lt 20 -and @(Get-VenvProcesses).Count -gt 0; $i++) { Start-Sleep -Milliseconds 250 }
    if (@(Get-VenvProcesses).Count -gt 0) {
        throw (T 'in_use_still_running')
    }
}

function Remove-BrokenDistInfo {
    <# Delete <pkg>-*.dist-info directories lacking METADATA: uv fails entirely on
       such remnants. Remove the package directory too since RECORD is gone and the
       new version would leave stale files behind (e.g. 1.2GB CUDA 12 DLLs on torch 2.13->2.14).
       Callers must have verified via Assert-VenvNotInUse that no process locks them. #>
    param([string[]]$Names)
    $site = Join-Path $Root '.venv\Lib\site-packages'
    foreach ($n in $Names) {
        Get-ChildItem -Path $site -Directory -Filter "$n-*.dist-info" -ErrorAction SilentlyContinue | ForEach-Object {
            if (-not (Test-Path (Join-Path $_.FullName 'METADATA'))) {
                Write-Log (T 'removing_broken_dist' @($_.Name)) 'INFO'
                Remove-Item -LiteralPath $_.FullName -Recurse -Force
                $pkgDir = Join-Path $site $n
                if (Test-Path $pkgDir) { Remove-Item -LiteralPath $pkgDir -Recurse -Force }
            }
        }
    }
}

function Install-Torch {
    param([string]$Uv, [switch]$Force)

    # Checking `import torch` alone is not enough: after an interrupted uninstall
    # (locked DLL), torch may still import while dist-info METADATA is gone, breaking
    # every subsequent uv call. Require metadata version to match torch.__version__.
    $installed = Invoke-VenvPython 'import importlib.metadata as m,torch,torchvision;v=m.version(''torch'');print(v if v==torch.__version__ and m.version(''torchvision'') else ''BROKEN'')'
    if ($installed -eq 'BROKEN') {
        Write-Log (T 'torch_broken') 'WARN'
        Remove-BrokenDistInfo -Names @('torch','torchvision')
        $Force = $true
    } elseif ($installed -and -not $Force) {
        Write-Log (T 'torch_already' @($installed)) 'INFO'
        return
    }

    Write-Log (T 'step2_torch') 'STEP'
    $gpu = Get-DriverCudaVersion
    if ($TorchVariant -ne 'auto') {
        Write-Log (T 'torch_manual' @($TorchVariant)) 'INFO'
    } elseif ($null -eq $gpu) {
        Write-Log (T 'torch_cpu') 'INFO'
    } elseif ($gpu -eq 0.0) {
        # Reached only if nvidia-smi changes format again: uv auto-detects, fallback installs CPU.
        Write-Log (T 'torch_gpu_unknown') 'WARN'
    } else {
        Write-Log (T 'torch_gpu' @($gpu)) 'INFO'
        Write-Log (T 'torch_gpu_note') 'INFO'
    }
    Write-Log (T 'torch_first_run_note') 'INFO'

    # Do not run uninstall before force-reinstall: uv uninstall stops partway on locked DLLs
    # without rolling back, leaving files intact without METADATA. Use a single reinstall call.
    if ($Uv) {
        # With auto, uv picks the right cuXXX backend using its upstream mapping.
        $torchArgs = @('pip','install','--python',$VenvPy,'torch','torchvision','--torch-backend',$TorchVariant)
        if ($Force) { $torchArgs += @('--reinstall-package','torch','--reinstall-package','torchvision') }
        Invoke-Native -Exe $Uv -Arguments $torchArgs -What (T 'torch_install_what') | Out-Null
    } else {
        $variant = $TorchVariant
        if ($variant -eq 'auto') { $variant = Resolve-TorchVariant }
        $index = "https://download.pytorch.org/whl/$variant"
        $torchArgs = @('-m','pip','install','--index-url',$index,'torch','torchvision')
        if ($Force) { $torchArgs += '--force-reinstall' }
        Invoke-Native -Exe $VenvPy -Arguments $torchArgs -What (T 'torch_install_what_var' @($variant)) | Out-Null
    }

    # Intentionally install torchvision from the same index as torch rather than
    # requirements.txt: otherwise pip installing torchvision for open_clip_torch
    # from PyPI would silently replace GPU torch with the PyPI CPU build.
}

function Test-LockApplies {
    <# requirements.lock is compiled for Windows + Python $PythonVersion (always used
       on fresh installs). If reusing an existing venv on another Python version
       (e.g. a dev 3.14 env), locked versions may lack wheels and trigger source builds,
       so fall back to requirements.txt ranges. Same when using system pip without uv. #>
    param([string]$Uv)
    if (-not $Uv -or -not (Test-Path $LockFile)) { return $false }
    $ver = Invoke-VenvPython 'import sys;print(''%d.%d'' % sys.version_info[:2])'
    if ($ver -eq $PythonVersion) { return $true }
    Write-Log (T 'lock_py_mismatch' @($ver, $LockFile, $PythonVersion)) 'INFO'
    return $false
}

function Install-Requirements {
    param([string]$Uv)
    Write-Log (T 'step3_reqs') 'STEP'
    $script:DepsMode = 'ranges'
    if (-not $Uv) {
        Invoke-Native -Exe $VenvPy -Arguments @('-m','pip','install','-r','requirements.txt') -What (T 'pkgs_install_what') | Out-Null
        return
    }

    $uvArgs = @('pip','install','--python',$VenvPy,'-r','requirements.txt')
    # Pin the already-installed torch/torchvision versions so a conflict with
    # requirements or transitive deps (e.g. sympy) cannot cause uv to swap GPU
    # torch for the PyPI CPU build. Conflicts surface explicitly and fall back to ranges.
    $torchPins = Invoke-VenvPython 'import importlib.metadata as m;print('' ''.join(n+''==''+m.version(n) for n in (''torch'',''torchvision'')))'
    if ($torchPins) {
        $pinFile = 'logs\torch-pin.txt'   # Relative path: absolute paths with spaces break under cmd.exe
        Set-Content -Path $pinFile -Value ($torchPins -split ' ') -Encoding ascii
        $uvArgs += @('-c', $pinFile)
    }
    # When onnxruntime-gpu is installed, prevent requirements (and rtmlib) from
    # pulling CPU onnxruntime back in: both share the same package directory and
    # overwriting breaks GPU support (or fails on locked DLLs). Override the
    # requirement with an unsatisfiable marker so uv ignores it.
    $hasGpuOrt = Invoke-VenvPython 'import importlib.metadata as m;m.version(''onnxruntime-gpu'');print(''yes'')'
    if ($hasGpuOrt -eq 'yes') {
        $override = 'logs\ort-override.txt'
        Set-Content -Path $override -Value "onnxruntime ; sys_platform == 'never'" -Encoding ascii
        $uvArgs += @('--overrides', $override)
        Write-Log (T 'ort_gpu_skip_already') 'INFO'
    }

    if (Test-LockApplies -Uv $Uv) {
        # Use the lockfile as constraints (exact versions + SHA-256 verification) without
        # removing existing packages such as torch (unlike uv sync / pip sync).
        $code = Invoke-Native -Exe $Uv -Arguments ($uvArgs + @('-c', $LockFile)) -What (T 'pkgs_install_what') -AllowFailure
        if ($code -eq 0) {
            $script:DepsMode = 'locked'
            return
        }
        if ($script:NativeOutput -match 'Hash mismatch') {
            throw (T 'lock_hash_mismatch' @($LockFile))
        }
        # torch is installed separately per GPU driver and not governed by the lockfile;
        # older drivers get older torch whose deps (e.g. sympy==1.13.1) may conflict.
        # Fall back to version ranges so installation still succeeds.
        Write-Log (T 'lock_fallback_warn' @($LockFile, $torchPins)) 'WARN'
    }
    Invoke-Native -Exe $Uv -Arguments $uvArgs -What (T 'pkgs_install_what') | Out-Null
}

function Install-OnnxRuntimeGpu {
    <# When an NVIDIA GPU and CUDA torch are present, replace onnxruntime with the
       GPU build (OCR / NudeNet / face all use ONNX; CPU builds lack CUDAExecutionProvider).
       It does not bundle CUDA/cuDNN — app/util.py preloads torch to reuse torch's copy,
       so the CUDA major version must match: cu12x -> onnxruntime-gpu 1.24.x (1.25+
       defaults to CUDA 13), cu13x -> latest. Re-run on every install because rtmlib
       can re-introduce CPU onnxruntime. Failures fall back to CPU without aborting. #>
    param([string]$Uv)
    $pinFile = 'logs\torch-pin.txt'
    $needCpu = $false
    $cpuLogKey = 'ort_cpu_torch'
    if ($TorchVariant -eq 'cpu') {
        $needCpu = $true
    } else {
        $driverCuda = Get-DriverCudaVersion
        if ($null -eq $driverCuda) {
            $needCpu = $true
            $cpuLogKey = 'ort_no_nv'
        } else {
            $cuda = Invoke-VenvPython 'import torch;print(torch.version.cuda or '''')'
            if (-not $cuda) { $needCpu = $true }
        }
    }
    if ($needCpu) {
        Write-Log (T $cpuLogKey) 'INFO'
        $hasGpuOrt = Invoke-VenvPython 'import importlib.metadata as m;m.version(''onnxruntime-gpu'');print(''yes'')'
        if ($hasGpuOrt -eq 'yes') {
            if ($Uv) {
                Invoke-Native -Exe $Uv -Arguments @('pip','uninstall','--python',$VenvPy,'onnxruntime','onnxruntime-gpu') -What (T 'ort_uninstall_what') -AllowFailure | Out-Null
                $cpuArgs = @('pip','install','--python',$VenvPy,'onnxruntime>=1.18')
                if (Test-Path $pinFile) { $cpuArgs += @('-c', $pinFile) }
                if (Test-LockApplies -Uv $Uv) {
                    $code = Invoke-Native -Exe $Uv -Arguments ($cpuArgs + @('-c', $LockFile)) -What (T 'ort_restore_what') -AllowFailure
                    if ($code -ne 0) {
                        if ($script:NativeOutput -match 'Hash mismatch') {
                            throw (T 'lock_hash_mismatch' @($LockFile))
                        }
                        Invoke-Native -Exe $Uv -Arguments $cpuArgs -What (T 'ort_restore_what') | Out-Null
                    }
                } else {
                    Invoke-Native -Exe $Uv -Arguments $cpuArgs -What (T 'ort_restore_what') | Out-Null
                }
            } else {
                Invoke-Native -Exe $VenvPy -Arguments @('-m','pip','uninstall','-y','onnxruntime','onnxruntime-gpu') -What (T 'ort_uninstall_what') -AllowFailure | Out-Null
                Invoke-Native -Exe $VenvPy -Arguments @('-m','pip','install','onnxruntime>=1.18') -What (T 'ort_restore_what') | Out-Null
            }
        }
        return
    }
    # Checking CUDAExecutionProvider alone is insufficient: a partial CPU overwrite can
    # leave GPU pybind paired with CPU onnxruntime.dll and still list CUDA. Require
    # metadata version to match the loaded module version.
    $have = Invoke-VenvPython 'import importlib.metadata as m,torch,onnxruntime as o;print(m.version(''onnxruntime-gpu'')==o.__version__ and ''CUDAExecutionProvider'' in o.get_available_providers())'
    if ($have -eq 'True') {
        Write-Log (T 'ort_already_gpu') 'INFO'
        return
    }
    if ($cuda -match '^12\.') { $spec = 'onnxruntime-gpu>=1.20,<1.25' }
    elseif ([int]($cuda -replace '\..*$', '') -ge 13) { $spec = 'onnxruntime-gpu' }
    else {
        # Legacy drivers like cu118 have no matching onnxruntime-gpu wheel on PyPI.
        Write-Log (T 'ort_unsupported_cuda' @($cuda)) 'INFO'
        return
    }
    Write-Log (T 'step4_ort_gpu' @($spec, $cuda)) 'STEP'
    try {
        if ($Uv) {
            Invoke-Native -Exe $Uv -Arguments @('pip','uninstall','--python',$VenvPy,'onnxruntime','onnxruntime-gpu') -What (T 'ort_uninstall_what') -AllowFailure | Out-Null
            $gpuArgs = @('pip','install','--python',$VenvPy,'--reinstall-package','onnxruntime-gpu',$spec)
            if (Test-Path $pinFile) { $gpuArgs += @('-c', $pinFile) }
            if (Test-LockApplies -Uv $Uv) {
                $code = Invoke-Native -Exe $Uv -Arguments ($gpuArgs + @('-c', $LockFile)) -What (T 'ort_install_what') -AllowFailure
                if ($code -ne 0) {
                    if ($script:NativeOutput -match 'Hash mismatch') {
                        throw (T 'lock_hash_mismatch' @($LockFile))
                    }
                    Invoke-Native -Exe $Uv -Arguments $gpuArgs -What (T 'ort_install_what') | Out-Null
                }
            } else {
                Invoke-Native -Exe $Uv -Arguments $gpuArgs -What (T 'ort_install_what') | Out-Null
            }
        } else {
            Invoke-Native -Exe $VenvPy -Arguments @('-m','pip','uninstall','-y','onnxruntime','onnxruntime-gpu') -What (T 'ort_uninstall_what') -AllowFailure | Out-Null
            Invoke-Native -Exe $VenvPy -Arguments @('-m','pip','install',$spec) -What (T 'ort_install_what') | Out-Null
        }
    } catch {
        if ($_.Exception.Message -eq (T 'lock_hash_mismatch' @($LockFile))) { throw }
        Write-Log (T 'ort_failed_fallback' @($_.Exception.Message)) 'WARN'
        if ($Uv) {
            # If the previous step used the lockfile, restore the locked CPU version as well.
            $restoreArgs = @('pip','install','--python',$VenvPy,'onnxruntime>=1.18')
            if (Test-Path $pinFile) { $restoreArgs += @('-c', $pinFile) }
            if ($script:DepsMode -eq 'locked' -or (Test-LockApplies -Uv $Uv)) {
                $rc = Invoke-Native -Exe $Uv -Arguments ($restoreArgs + @('-c', $LockFile)) -What (T 'ort_restore_what') -AllowFailure
                if ($rc -ne 0) {
                    Invoke-Native -Exe $Uv -Arguments $restoreArgs -What (T 'ort_restore_what') -AllowFailure | Out-Null
                }
            } else {
                Invoke-Native -Exe $Uv -Arguments $restoreArgs -What (T 'ort_restore_what') -AllowFailure | Out-Null
            }
        } else {
            Invoke-Native -Exe $VenvPy -Arguments @('-m','pip','install','onnxruntime>=1.18') -What (T 'ort_restore_what') -AllowFailure | Out-Null
        }
        return
    }
    # Open a real session using onnxruntime's bundled sample model: listing CUDA provider
    # does not guarantee cuDNN/CUDA DLLs load, and otherwise onnxruntime falls back to CPU silently.
    $ok = Invoke-VenvPython 'import os,torch,onnxruntime as o;p=os.path.join(os.path.dirname(o.__file__),''datasets'',''mul_1.onnx'');print(o.InferenceSession(p,providers=[''CUDAExecutionProvider'',''CPUExecutionProvider'']).get_providers()[0]==''CUDAExecutionProvider'' if os.path.exists(p) else ''CUDAExecutionProvider'' in o.get_available_providers())'
    if ($ok -eq 'True') { Write-Log (T 'ort_gpu_ready') 'OK' }
    else { Write-Log (T 'ort_gpu_cpu_fallback') 'WARN' }
}

function Test-Imports {
    $mods = @('fastapi','uvicorn','numpy','sklearn','PIL','torch','open_clip','onnxruntime','cv2','yaml','transformers','qrcode')
    $r = Invoke-VenvPython ('import ' + ($mods -join ',') + ';print(chr(111)+chr(107))')
    if ($r -eq 'ok') { return $true }
    # Retry imports individually on failure so the actual exception is logged.
    foreach ($m in $mods) {
        $out = @(& cmd.exe /c "$VenvPy -c `"import $m`" 2>&1")
        if ($LASTEXITCODE -ne 0) {
            Write-Log (T 'import_failed' @($m)) 'ERROR'
            $out | Select-Object -Last 6 | ForEach-Object { Write-Log "  $_" 'ERROR' }
        }
    }
    return $false
}

function Write-Stamp {
    $lines = @(Get-ExpectedStamp)
    $py    = Invoke-VenvPython 'import sys;print(sys.version.split()[0])'
    $torch = Invoke-VenvPython 'import torch;print(torch.__version__)'
    $cuda  = Invoke-VenvPython 'import torch;print(torch.version.cuda)'
    $avail = Invoke-VenvPython 'import torch;print(torch.cuda.is_available())'
    $lines += "installed_at=$(Get-Date -Format 's')"
    $lines += "python=$py"
    $lines += "torch=$torch  cuda_build=$cuda  cuda_available=$avail"
    # Record whether packages came from the lockfile (displayed in System Diagnostics).
    if ($script:DepsMode -eq 'locked') { $lines += "packages=locked ($LockFile)" }
    else { $lines += 'packages=ranges (requirements.txt)' }
    Set-Content -Path $StampAbs -Value $lines -Encoding utf8
    Write-Log (T 'env_ready_summary' @($py, $torch, $cuda, $avail)) 'OK'
    if ($cuda -ne 'None' -and $avail -eq 'False') {
        Write-Log (T 'cuda_driver_old') 'WARN'
    }
}

function Initialize-Environment {
    if (-not $RepairTorch -and (Test-EnvReady)) { return }

    Write-Log "===== Setup check started $(Get-Date -Format 's') (lang=$script:UiLang) =====" 'DEBUG'

    # Check VC++ Runtime first so users who decline UAC do not waste hundreds of MB downloading.
    Install-VcRuntime

    $uv = Find-Uv
    if (-not $uv) {
        try { $uv = Install-Uv }
        catch {
            Write-Log (T 'uv_download_failed' @($_.Exception.Message)) 'WARN'
            if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
                throw (T 'no_uv_no_python')
            }
            Write-Log (T 'fallback_sys_py') 'WARN'
        }
    }

    if (-not (Test-Path $VenvPy)) { New-Venv -Uv $uv }
    else {
        Write-Log (T 'step1_venv') 'STEP'
        Assert-VenvNotInUse
    }

    Install-Torch -Uv $uv -Force:$RepairTorch
    Install-Requirements -Uv $uv
    Write-Log (T 'step4_verify') 'STEP'
    Install-OnnxRuntimeGpu -Uv $uv

    if (-not (Test-Imports)) { throw (T 'imports_failed_throw') }
    Write-Stamp
}

# ---------- Launch ----------

function Get-PortState {
    <# 'free' / 'ours' / 'other'. TCP reachability alone cannot distinguish another
       program on the same port from an existing OwnLens instance; /healthz does. #>
    param([int]$TargetPort)
    $client = New-Object Net.Sockets.TcpClient
    try { $client.Connect('127.0.0.1', $TargetPort); $client.Close() }
    catch { return 'free' }
    finally { $client.Dispose() }
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$TargetPort/healthz" -UseBasicParsing -TimeoutSec 5
        if ($r.Content -match '"status"\s*:\s*"ok"') { return 'ours' }
    } catch {}
    return 'other'
}

function Get-ReservedPortRanges {
    <# Windows (WinNAT / Hyper-V / WSL2 / Docker Desktop) dynamically reserves large
       TCP port ranges that show no owner in netstat yet fail bind with WinError 10013.
       Skip reserved ranges so startup does not crash immediately. Returns @( @{Lo;Hi} ...)
       or an empty array on parse failure (Test-PortBindable acts as fallback). #>
    $ranges = @()
    try {
        $prev = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        # Invoke via cmd so PS 5.1 does not wrap stderr in ErrorRecord.
        # netsh output is localized, but data rows are always "<int> <whitespace> <int>".
        $out = cmd /c 'netsh interface ipv4 show excludedportrange protocol=tcp' 2>$null
        $ErrorActionPreference = $prev
        foreach ($line in $out) {
            if ($line -match '^\s*(\d+)\s+(\d+)') {
                $ranges += [pscustomobject]@{ Lo = [int]$matches[1]; Hi = [int]$matches[2] }
            }
        }
    } catch {}
    # PowerShell unrolls single-element arrays on return; callers wrap with @(...).
    return $ranges
}

function Test-PortBindable {
    <# Verify bindability directly: catches reserved ranges, occupied ports, and
       permission errors. Immediately Stop() to release for uvicorn. #>
    param([string]$BindAddr, [int]$TargetPort)
    $listener = $null
    try {
        $listener = New-Object Net.Sockets.TcpListener([Net.IPAddress]::Parse($BindAddr), $TargetPort)
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        if ($listener) { try { $listener.Stop() } catch {} }
    }
}

function Resolve-StartPort {
    <# Scan upward from Preferred for the first non-reserved, bindable port.
       Linear scan keeps the production library (8010) separate from test (8011).
       If an unbindable port responds as our own instance, return Attach = $true.
       Returns [pscustomobject]@{ Port; Attach }. #>
    param([int]$Preferred, [string]$BindAddr)
    $reserved = @(Get-ReservedPortRanges)
    $inReserved = {
        param($p)
        foreach ($r in $reserved) { if ($p -ge $r.Lo -and $p -le $r.Hi) { return $true } }
        return $false
    }
    foreach ($p in $Preferred..([Math]::Min($Preferred + 400, 65535))) {
        if (& $inReserved $p) { continue }
        if (Test-PortBindable -BindAddr $BindAddr -TargetPort $p) {
            return [pscustomobject]@{ Port = $p; Attach = $false }
        }
        if ((Get-PortState -TargetPort $p) -eq 'ours') {
            return [pscustomobject]@{ Port = $p; Attach = $true }
        }
    }
    throw (T 'port_exhausted' @($Preferred))
}

function Start-BrowserWhenReady {
    param([int]$TargetPort, [string]$OpenTarget = "http://127.0.0.1:$TargetPort")
    # Wait until /healthz responds before opening the browser so slow first-run
    # model loading does not show a connection error. Use /healthz rather than TCP
    # connect because a bound socket does not mean the app is ready to serve.
    $job = {
        param($p, $target)
        $ProgressPreference = 'SilentlyContinue'
        for ($i = 0; $i -lt 450; $i++) {
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:$p/healthz" -UseBasicParsing -TimeoutSec 3
                if ($r.StatusCode -eq 200) { Start-Process -FilePath $target; return }
            } catch {}
            Start-Sleep -Milliseconds 400
        }
    }
    Start-Job -ScriptBlock $job -ArgumentList $TargetPort, $OpenTarget | Out-Null
}

function Start-DesktopWindow {
    <# Launch the desktop window with pythonw (no console) and return immediately so
       this console closes. desktop_window spawns the server as a child process and
       writes logs\desktop.log and logs\server.log. If a window is already open for
       the same library, the new process brings it to the front. #>
    param([string]$BindAddr, [int]$TargetPort)
    Repair-VenvGuiLauncher   # Older setups built .venv with uv's console pythonw shim
    $pyw = Join-Path $Root '.venv\Scripts\pythonw.exe'
    Start-Process -FilePath $pyw -WorkingDirectory $Root `
        -ArgumentList @('-m', 'app.desktop_window', '--host', $BindAddr, '--port', $TargetPort)
    Write-Log (T 'desktop_opened') 'OK'
}

$exitCode = 0
try {
    Initialize-Environment

    if ($EnsureOnly) {
        Write-Host ''
        Write-Log (T 'ensure_done') 'OK'
        exit 0
    }

    $bind = '127.0.0.1'

    # Without WebView2, pywebview silently falls back to IE (blank page). Check while
    # this console is still attached so browser-mode fallback can own the server lifetime.
    if ($Desktop) {
        & $VenvPy -m app.desktop_window --check-webview2
        if ($LASTEXITCODE -ne 0) {
            Write-Log (T 'no_webview2') 'WARN'
            $Desktop = $false
        }
    }

    # Reuse an existing OwnLens instance on the preferred port rather than starting a second one.
    # In desktop mode, desktop_window attaches without stopping the server when closed.
    if ((Get-PortState -TargetPort $Port) -eq 'ours') {
        Write-Log (T 'already_running' @($Port)) 'WARN'
        $openTarget = "http://127.0.0.1:$Port"
        if ($Desktop) { Start-DesktopWindow -BindAddr $bind -TargetPort $Port; exit 0 }
        if (-not $NoBrowser) { Start-Process -FilePath $openTarget }
        exit 0
    }

    # Find a bindable port. Windows WinNAT / Hyper-V / WSL2 / Docker often reserve
    # large TCP ranges (commonly 8000-8200), causing WinError 10013 even when netstat shows nothing.
    $wantPort = $Port
    $resolved = Resolve-StartPort -Preferred $wantPort -BindAddr $bind
    $Port = $resolved.Port
    if ($resolved.Attach) {
        Write-Log (T 'already_running' @($Port)) 'WARN'
        $openTarget = "http://127.0.0.1:$Port"
        if ($Desktop) { Start-DesktopWindow -BindAddr $bind -TargetPort $Port; exit 0 }
        if (-not $NoBrowser) { Start-Process -FilePath $openTarget }
        exit 0
    }
    if ($Port -ne $wantPort) {
        Write-Log (T 'port_reassigned' @($wantPort, $Port)) 'WARN'
    }

    # Guard against a race where another program binds the newly chosen port.
    if ((Get-PortState -TargetPort $Port) -eq 'other') {
        throw (T 'port_occupied' @($Port))
    }

    $openTarget = "http://127.0.0.1:$Port"

    if ($Desktop) {
        # Server runs as a child of the desktop window and stops with it; close this console.
        Start-DesktopWindow -BindAddr $bind -TargetPort $Port
        exit 0
    }

    if (-not $NoBrowser) { Start-BrowserWhenReady -TargetPort $Port -OpenTarget $openTarget }

    Write-Host ''
    Write-Host (T 'starting_local' @($openTarget)) -ForegroundColor Cyan
    Write-Host (T 'close_window_stop') -ForegroundColor DarkGray
    Write-Host ''

    $ErrorActionPreference = 'Continue'
    $env:LIS_SERVER_HOST = $bind
    $env:LIS_SERVER_PORT = "$Port"
    & $VenvPy -m uvicorn app.main:app --host $bind --port $Port
    $exitCode = $LASTEXITCODE
    if ($exitCode -ne 0) {
        Write-Log (T 'server_exited' @($exitCode)) 'ERROR'
        if (-not $NoPrompt) { try { Read-Host (T 'press_enter_close') | Out-Null } catch {} }
    }
} catch {
    Write-Host ''
    Write-Log (T 'fatal_title') 'ERROR'
    Write-Log $_.Exception.Message 'ERROR'
    Write-Host ''
    Write-Host '---------------------------------------------' -ForegroundColor DarkGray
    Write-Host (T 'fatal_log' @($LogFile)) -ForegroundColor Yellow
    Write-Host (T 'fatal_causes') -ForegroundColor Yellow
    Write-Host (T 'fatal_reinstall') -ForegroundColor Yellow
    Write-Host '---------------------------------------------' -ForegroundColor DarkGray
    if (-not $NoPrompt) { try { Read-Host (T 'press_enter_close') | Out-Null } catch {} }
    $exitCode = 1
}
exit $exitCode
