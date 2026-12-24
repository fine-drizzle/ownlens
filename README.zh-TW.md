<div align="center">

<img src="static/icons/icon-192.png" width="76" height="76" alt="OwnLens 圖示" />

# OwnLens

**裝在自己電腦裡的照片與影片搜尋庫。不用先打標籤、不用傳上雲端，想到什麼畫面直接搜出來。**

[![授權：Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![測試](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml/badge.svg)](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml)
![桌面與瀏覽器皆可用](https://img.shields.io/badge/runs%20on-Desktop%20%26%20Browser-0078d6.svg)
![免複雜設定](https://img.shields.io/badge/setup-zero%20config-3776ab.svg)
![100% 本機 · 零雲端](https://img.shields.io/badge/privacy-100%25%20local%20%C2%B7%20zero%20cloud-2ea44f.svg)

<h3>
  <a href="https://github.com/fine-drizzle/ownlens/releases">⬇ 下載釋出版本（.exe ／ 免安裝 .zip）</a> · <a href="#快速開始">macOS / Linux 啟動方式</a>
</h3>

[English](README.md) · **繁體中文** · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

</div>

<br />

[![觀看 OwnLens 18 秒功能簡介動畫](docs/media/ownlens-preview.gif)](docs/media/ownlens.mp4)

<sub>點一下動畫觀看 1080p MP4 完整版 · 18 秒無聲快速導覽</sub>

---

## 為什麼會有 OwnLens？

硬碟裡的照片、截圖和影片一多，檔名幾乎都是 `IMG_4821.jpg` 或 `VID_20240812.mp4`。雲端相簿得把私人收藏上傳到別人的伺服器，一般看圖軟體又只能搜檔名和日期。

OwnLens 把整套搜尋搬回你自己的電腦，完全離線運作。指定好資料夾就能直接用，不會更動、也不會上傳你原本的任何檔案。

| 你會在意的事 | OwnLens | 雲端相簿 | 傳統看圖軟體 |
|---|---|---|---|
| **完全留在自己硬碟** | ✅ 離線、零雲端 | ❌ 必須上傳 | ✅ 本機 |
| **直接形容畫面搜尋** | ✅ 中英日通吃 | ✅ 雲端處理 | ❌ 只能搜檔名 |
| **收藏與搜尋影片時刻** | ✅ 直達秒數；可用名稱或畫面搜 | ⚠️ 僅大略片段 | ❌ |
| **影片暫停任意秒數即搜相似** | ✅ 任意時間點直接找 | ❌ | ❌ |
| **姿勢、衣著、場景與多圖組合** | ✅ 最多混搭 5 張參考圖 | ❌ | ❌ |
| **多條件篩選＋選配裸露搜尋** | ✅ 安全模式、裸露、人物、日期、標籤 | ❌ | ❌ 僅基本欄位 |
| **智慧相簿＋AI 自動建議加入** | ✅ 規則自動收錄＆推薦可加入媒體 | ⚠️ 僅基本自動相簿 | ❌ 全靠手動 |
| **自訂標籤自動學習分類** | ✅ 標幾張正反例自動排全庫 | ❌ | ❌ 手動貼標 |

---

## 可以做到什麼

### 1. 形容畫面就能搜、收藏精彩時刻，還能搜尋大量時刻收藏

想到什麼直接打字（中、英、日皆可），不用事先改檔名或打標籤；打開選配的圖中文字搜尋後，截圖、簡報與收據裡的字也能找出來。

影片搜尋會**直接跳到命中的那一秒**。喜歡的畫面可以一鍵收藏（也能存成循環片段、排成重播清單），下次點一下直接從那裡開始看。就算累積了幾百、上千個時刻收藏，一樣能用**名稱**或**直接形容畫面**快速搜出來。

![影片暫停收藏時刻並即時搜尋相似媒體示意圖](docs/media/ui-moments-instant-search-zh-TW.webp)

[詳細用法：影片播放、時刻收藏與即時找相似 →](docs/zh-TW/VIDEO-AND-MOMENTS.md)

---

### 2. 影片任意秒數即時找相似，加上姿勢、衣著、場景與多圖組合

在影片的**任意時間點**停下來，馬上就能找相似畫面；也能直接拖入電腦裡的外部圖片以圖搜圖，不必先匯入圖庫。

除了「整張像」，還能單獨指定要搜**姿勢**、**衣著**、**場景**（自動排除人物）或**人物**——甚至混搭最多 5 張圖，例如拿 A 的姿勢、配 B 的背景、再套 C 的穿搭，或鎖定姿勢只換背景。

![多圖拆軸組合搜尋示意圖：混搭姿勢、場景與衣著找出交集結果](docs/media/ui-similarity-compose-zh-TW.webp)

[詳細用法：相似度搜尋、姿勢、衣著與多圖組合 →](docs/zh-TW/SIMILARITY-AND-COMPOSITION.md)

---

### 3. 多種篩選條件、選配裸露搜尋與自動學習標籤

在同一個面板自由疊加**人物**、**畫面人數**（`1` / `2` / `3+`）、**日期**、**資料夾**、**相簿**、**媒體類型**（含只搜時刻收藏），並隨時存成常用組合。

打開選配的**裸露搜尋**後，平常旁邊有人可一鍵切到「只看安全」，也能直接篩選「無露點／有露點／全裸」。自訂標籤只要標幾張「是」與「不是」，就會自動幫整座圖庫分類排序。

![整合篩選面板示意圖：人物、人數、主動學習標籤、安全模式與智慧相簿](docs/media/ui-powerful-filters-zh-TW.webp)

[詳細用法：搜尋、整合篩選與裸露過濾 →](docs/zh-TW/SEARCH-AND-FILTERS.md)

---

### 4. 智慧相簿自動收錄，手動相簿還會自動建議可加入媒體

把篩選條件存成**智慧相簿**，以後新加入的照片與影片只要符合就會自動收進來。一般**手動相簿**累積足夠內容後，還會**自動建議圖庫裡其他風格相近、還沒放進來的照片與影片**，一鍵加入、略過或標記不適合，越用越懂你。

![智慧相簿自動收錄與手動相簿自動建議加入兩張媒體示意圖](docs/media/ui-smart-albums-suggest-zh-TW.webp)

[詳細用法：智慧相簿、相簿自動推薦與自訂標籤 →](docs/zh-TW/ALBUMS-AND-TAGS.md)

---

### 5. 安心離線、不碰原檔，手機也能在家連進來看

所有索引與縮圖都獨立存放，原檔絕不被修改；內建重複檔案檢查、30 天可還原回收桶、系統匣常駐與一鍵秒鎖。同一組 Wi-Fi 下掃 QR code 就能用手機瀏覽整座圖庫，介面支援繁中、簡中、英文與日文。

[詳細用法：隱私、桌面快捷與進階設定 →](docs/zh-TW/PRIVACY-AND-SETUP.md)

---

## 使用文件

想查快捷鍵、詳細操作步驟或進階設定，請看 **[繁體中文文件總覽](docs/zh-TW/README.md)**（[English Docs](docs/README.md)）：

| 文件 | 內容 |
| --- | --- |
| [影片播放、時刻收藏與即時找相似](docs/zh-TW/VIDEO-AND-MOMENTS.md) | 收藏單幀／片段、搜尋大量時刻收藏、任意秒數找相似與快捷鍵 |
| [相似度搜尋、姿勢、衣著與多圖組合](docs/zh-TW/SIMILARITY-AND-COMPOSITION.md) | 以圖搜圖、姿勢／衣著／場景／人物、5 槽混搭與視覺地圖 |
| [搜尋、整合篩選與裸露過濾](docs/zh-TW/SEARCH-AND-FILTERS.md) | 語意與圖中文字搜尋、人物人數、日期捲軸、裸露與安全模式 |
| [智慧相簿、相簿自動推薦與自訂標籤](docs/zh-TW/ALBUMS-AND-TAGS.md) | 智慧相簿、自動建議加入媒體、自訂標籤、重複檢查與回收桶 |
| [隱私、桌面快捷與進階設定](docs/zh-TW/PRIVACY-AND-SETUP.md) | 離線隱私、秒鎖、手機 Wi-Fi 瀏覽、選配功能與備份搬家 |
| [Troubleshooting](docs/TROUBLESHOOTING.md) · [Architecture](docs/ARCHITECTURE.md) · [模型授權與指紋](docs/zh-TW/MODEL-LICENSES.md) | 系統診斷、離線模型包、架構說明與模型授權 |

---

## 快速開始

預留約 3～5 GB 硬碟空間放執行環境與縮圖。有 NVIDIA 顯示卡會自動加速，**純 CPU 筆電也能直接跑。**

### 方式一：現成打包版（Windows 免設定）
1. 到 [Releases](https://github.com/fine-drizzle/ownlens/releases) 下載 **`OwnLens-Setup-<version>.exe`** 或免安裝 **`OwnLens-Portable-<version>.zip`**。
2. 執行安裝（或解壓縮）後開啟 **OwnLens**。
3. 設定登入密碼、選擇需要的功能與媒體資料夾即可開始使用。

### 方式二：從原始碼執行（macOS、Linux 或任何含 Python 3.12 的系統）
```bash
git clone https://github.com/fine-drizzle/ownlens.git
cd ownlens
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8010
```
接著用任何瀏覽器開啟 `http://127.0.0.1:8010` 即可。*（建議安裝 `ffmpeg` 以支援影片播放與擷取畫面；macOS／Linux 一鍵打包版已列入開發計畫。）*

<details>
<summary>首次啟動下載、SmartScreen 提示、手機連線、更新與備份</summary>

- **首次啟動：** 現成安裝版第一次啟動會自動下載獨立執行環境（約 3～5 GB），之後每次打開只要幾秒。
- **SmartScreen 提示：** Windows 打包檔尚未購買商業簽章，第一次執行若出現提示點「其他資訊 › 仍要執行」即可；每次釋出皆附 `.sha256` 校驗檔。
- **連接埠自動避讓：** 若 `8010` 被佔用，啟動器會自動切換下一個可用連接埠。
- **離線電腦：** 進階功能只會在你開啟時才下載所需檔案，設定頁支援切換鏡像站與離線打包（見 [Troubleshooting](docs/TROUBLESHOOTING.md#model-downloads)）。
- **手機同 Wi-Fi 瀏覽：** 開啟 **設定 › 一般 › 手機與區域網路連線**（免重啟），掃 QR code 連線 `http://ownlens.local:8010`。防火牆請只勾選**私人網路**。
- **更新與備份：** 關閉後直接覆蓋新版即可；資料全在 `data/` 內，複製該資料夾就能備份或搬到新電腦。移除程式時會刻意保留 `data/` 與 `logs/`。

</details>

---

## 隱私原則與防護

- **預設只走本機、零遙測：** 預設只綁定 `127.0.0.1`，沒有自動更新連線或使用統計。
- **內建強制未成年人防護：** 僅供合法、經同意且由成年人擁有的個人收藏；索引時自動檢查並排除疑似未成年人的影像。
- **敏感功能預設關閉：** 臉部分群與裸露篩選預設皆關閉，須自行到設定開啟才會下載。
- **回報問題提醒：** 發 Issue 請勿附上私人或露骨圖片，可從 **設定 › 進階 › 系統診斷** 複製純文字報告。

---

## 開發計畫（Roadmap）

- [ ] **macOS（Apple Silicon）與 Linux** 一鍵啟動與打包安裝檔
- [ ] **Winget 與 Scoop** 指令一行安裝
- [ ] **Windows 程式碼數位簽章**
- [ ] **選配 Docker 映像檔**（方便裝在 NAS 或家用伺服器）

歡迎到 [Issues](https://github.com/fine-drizzle/ownlens/issues) 提出建議或投票。

---

## 給開發者的技術架構與模型授權

這個儲存庫本身**不包含任何 AI 模型權重檔**。各模型只會在你啟用對應功能時才下載到本機，使用時須遵守上游模型各自的授權條款。詳細來源網址與 SHA-256 指紋請見 [`docs/zh-TW/MODEL-LICENSES.md`](docs/zh-TW/MODEL-LICENSES.md)。

| 底層模型 | 在程式裡負責什麼 | 授權條款 | 預設狀態 |
|---|---|---|---|
| SigLIP2 / OpenCLIP / DINOv2 | 多語言自然語意搜尋、視覺相似比對 | Apache-2.0 / MIT | 開啟 |
| RTMPose + YOLOX (MMPose) | 人物身體姿勢估計與姿勢相似軸 | Apache-2.0（YOLOX 偵測器訓練自非商用 Human-Art） | 開啟 |
| SigLIP2 年齡分類器、YuNet | 強制未成年人安全防護檢查 | Apache-2.0 / MIT | 永遠開啟 |
| SAM 2.1 | 人物輪廓分割與排除人物的純場景比對 | Apache-2.0 | 關閉 |
| PP-OCRv6 | 圖片與截圖內的中日英文字辨識 | Apache-2.0 | 關閉 |
| InsightFace `buffalo_l` | 人物臉部分群與跨媒體人物篩選 | **僅限非商業研究用途** | 關閉 |
| NudeNet 640m | 選配的場合安全／裸露程度過濾 | **AGPL-3.0** | 關閉 |

<details>
<summary>系統架構與進階環境變數（點此展開）</summary>

- **後端：** FastAPI（`app/`）、SQLite 儲存中繼資料與標籤、NumPy `float32` 向量檢索、每標籤獨立訓練的 scikit-learn 邏輯迴歸分類器與背景任務佇列。
- **前端：** 原生 React 搭配 [htm](https://github.com/developit/htm)，免打包建置，資源皆內建於 `static/vendor/`。
- **推論引擎：** PyTorch 與 ONNX Runtime（自動切換 CPU 或 CUDA），非 Hugging Face Hub 來源皆鎖定 SHA-256 驗證。

更多細節見 [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)、[姿勢相似說明](docs/zh-TW/POSE-SIMILARITY.md)、[多語系指南](docs/zh-TW/I18N.md) 與[文件總覽](docs/zh-TW/README.md)。

| 環境變數 | 預設值 | 用途 |
|---|---|---|
| `LIS_DATA_DIR` | `./data` | 資料庫、縮圖與已下載模型的存放路徑 |
| `LIS_CLIP_MODEL` | `ViT-B-16-SigLIP2` | 預設語意搜尋模型架構 |
| `LIS_CLIP_PRETRAINED` | `webli` | 預設語意搜尋權重標籤 |
| `LIS_VISUAL_MODEL` | `dinov2-base` | 預設視覺相似比對模型 |

</details>

---

## 貢獻與授權

- **診斷與排錯：** **設定 › 進階 › 系統診斷** 或 [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md)。
- **參與貢獻：** 請先閱讀 [CONTRIBUTING.md](CONTRIBUTING.md) 與[行為準則](CODE_OF_CONDUCT.md)。
- **資安回報：** 請依 [SECURITY.md](SECURITY.md) 私下聯繫。
- **開源授權：** Apache-2.0，詳見 [`LICENSE`](LICENSE) 與 [`NOTICE`](NOTICE)。
