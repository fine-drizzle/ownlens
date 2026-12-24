[English](../MODEL-LICENSES.md) · **繁體中文** · [文件總覽](README.md)

# 模型授權、來源與權重指紋

> 這份文件有兩個用途:(1) 讓使用者知道**自己下載了什麼、可以拿它做什麼**;
> (2) 讓維護者在新增模型時有一份必填清單。
>
> **這不是法律意見。** 商業使用前請自行確認,特別是下面標記為「不可商用」與
> 「授權不明」的兩列。
>
> 最後查證日期:2026-09-10(NudeNet 為 2026-09-19;SAM 2.1 與 PP-OCRv6 為 2026-09-23;
> 兒童照片判斷為 2026-10-05)。

---

## 0. 誰受哪一條約束

這個專案**不散布任何模型權重** —— 程式碼只是在使用者的機器上把權重抓下來。
這件事對授權責任的分配影響很大:

| | 約束對象 |
|---|---|
| 模型權重的授權(MIT / Apache-2.0 / 非商用) | **使用者**。複製與使用權重的是他們的機器,不是這個 repo。 |
| 我們實際散布的程式碼所連結的授權(OpenCLIP MIT、MMPose/mmdeploy/rtmlib Apache-2.0) | **本專案**。保留 NOTICE 與著作權標示。 |
| `static/vendor/` 的前端程式庫（React、ReactDOM、htm） | **本專案**。隨 repo 散布的第三方 JS，完整授權原文與著作權標示見 [`static/vendor/LICENSES.txt`](../../static/vendor/LICENSES.txt) 與 [`NOTICE`](../../NOTICE)。 |
| `static/vendor/fonts/` 的四套字型 | **本專案**。隨 repo 散布的第三方字型素材，OFL 的通知義務確實落在我們身上 —— 授權原文見 [`static/vendor/fonts/OFL.txt`](../../static/vendor/fonts/OFL.txt)。 |

因此 README 要做的是**如實告知**,而不是代使用者承擔。

---

## 1. 授權表

### 1.1 搜尋與視覺(預設會用到)

| 模型 | 用途 | 授權 | 可否商用 | 來源 |
|---|---|---|---|---|
| `open_clip_torch`(函式庫) | CLIP 推論 | MIT | ✅ | [github](https://github.com/mlfoundations/open_clip) |
| `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | 語意搜尋(較小) | MIT | ✅(見註 A) | [HF](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) |
| `laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K`(registry 鍵 `ViT-L-14`) | 語意搜尋(品質最佳) | MIT | ✅(見註 A) | [HF](https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K) |
| `timm/ViT-B-16-SigLIP2` | **預設**語意搜尋(多語言) | Apache-2.0 | ✅ | [HF](https://huggingface.co/timm/ViT-B-16-SigLIP2) |
| `facebook/dinov2-small` | 視覺相似、場景/衣著軸（舊版相容） | Apache-2.0 | ✅ | [HF](https://huggingface.co/facebook/dinov2-small) |
| `facebook/dinov2-base` | **預設**視覺相似、場景/衣著軸 | Apache-2.0 | ✅ | [HF](https://huggingface.co/facebook/dinov2-base) |

> **註 A** — 這兩個 LAION 發布的 checkpoint 的 model card 都寫著「任何已部署的
> 用途,無論商業與否,目前都在範圍之外」,並把監控與人臉辨識列為**永遠**
> 不適用。這是作者在 card 裡的**使用建議**,不是 MIT 授權書裡的條件 ——
> MIT 本身沒有使用領域限制。兩者都照實寫在這裡,由你自己判斷。
> 訓練資料(`ViT-B-*` 是 LAION-2B、`ViT-L-14` 是 DataComp-1B)都是未經篩選的
> 網路抓取資料,其資料集條款與權重授權是分開的。

### 1.2 姿態(預設啟用)

| 模型 | 用途 | 授權 | 可否商用 | 來源 |
|---|---|---|---|---|
| RTMPose `rtmpose-l` / `rtmpose-m` | 關鍵點 | MMPose 專案 Apache-2.0(權重未另外宣告) | ⚠️ 見註 B | [mmpose](https://github.com/open-mmlab/mmpose) |
| YOLOX `yolox_nano_8xb8-300e_humanart` | **預設**人框偵測 | 程式碼 Apache-2.0;**權重訓練自非商用資料集** | ⚠️ **見註 C** | [mmpose](https://github.com/open-mmlab/mmpose) |
| `rtmlib`(函式庫) | ONNX 推論包裝 | Apache-2.0 | ✅ | [rtmlib](https://github.com/Tau-J/rtmlib) |

> **註 B** — MMPose 只說「本專案以 Apache 2.0 釋出」,**沒有區分程式碼與權重**,
> download.openmmlab.com 也沒有另外的條款頁。把權重視為 Apache-2.0 是合理的
> 讀法,但沒有任何權威來源明講。訓練資料 `body7` 混合了 AI Challenger、
> MS COCO、CrowdPose、MPII、sub-JHMDB、Halpe、PoseTrack18;其中只有 COCO 的
> 標註授權(CC BY 4.0)可以確認,其餘未能查證,請勿逕自當作可商用。
>
> **註 C** — ⚠️ **這是預設啟用的路徑,值得特別注意。** YOLOX 偵測器訓練自
> **Human-Art**,而 Human-Art 明確只授權**非商業用途**(下載需填授權表格,
> 條款寫明 non-commercial,且禁止私下轉傳)。資料集的非商用限制是否會傳遞到
> 用它訓練出來的權重,法律上未有定論,但曝險是真的。商業情境下應改用其他
> 偵測器或自行確認。

### 1.2b 兒童照片不進圖庫(強制,2026-10-05 新增;`app/minor_guard.py`)

| 模型 | 用途 | 授權 | 可否商用 | 來源 |
|---|---|---|---|---|
| `prithivMLmods/Age-Classification-SigLIP2`(revision `b41e62c`) | 臉部年齡分類,第一次掃描時下載約 355 MB | Apache-2.0(模型與資料集皆宣告;**資料集未說明照片來源**) | ⚠️ 見 caveat | [HF](https://huggingface.co/prithivMLmods/Age-Classification-SigLIP2) |
| OpenCV Model Zoo YuNet `face_detection_yunet_2023mar.onnx`(commit `f12e127`) | 找臉,約 230 KB;用 `cv2.FaceDetectorYN` 推論 | MIT | ✅ | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |

> 找臉刻意**不**沿用人物辨識的 InsightFace `buffalo_l`(僅限非商業研究):這個功能是
> 強制的,每個使用者都會下載它,依 §4 規則 6 不能是需要注意授權的權重。

### 1.3 選配功能(預設關閉)

| 模型 | 用途 | 授權 | 可否商用 | 來源 |
|---|---|---|---|---|
| InsightFace `buffalo_l` | 人物辨識 | 程式碼 MIT;**權重僅限非商業研究** | ❌ **不可商用** | [insightface](https://github.com/deepinsight/insightface) |
| NudeNet `640m.onnx`(v3.4) | 裸露判斷的正式來源(2026-09-20 起):18 類露／遮框逐人索引,驅動搜尋與組合搜尋的裸露篩選 | **AGPL-3.0**(模型檔 metadata 自述;repo LICENSE 亦同) | ❓ 見註 E | [release](https://github.com/notAI-tech/NudeNet/releases/tag/v3.4-weights)・[LICENSE](https://raw.githubusercontent.com/notAI-tech/NudeNet/v3/LICENSE) |
| `facebook/sam2.1-hiera-small`(SAM 2.1,2026-09-23 新增) | 人物輪廓・場景／背景軸,取代邊界框排除法(不是衣物分割;見註 F) | Apache-2.0 | ✅ | [HF](https://huggingface.co/facebook/sam2.1-hiera-small)・[LICENSE](https://github.com/facebookresearch/sam2#license) |
| PP-OCRv6 small 偵測＋辨識(RapidOCR 3.9.2 的 ONNX 匯出,2026-09-23 新增) | 圖中文字搜尋(`app/ocr.py`、`app/ocr_index.py`);按「建立索引」才下載,約 30 MB | Apache-2.0(PaddleOCR 與 RapidOCR 皆是;權重未另外宣告) | ✅ | [RapidOCR 模型庫](https://www.modelscope.cn/models/RapidAI/RapidOCR)・[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) |

> **InsightFace** 的限制寫得非常清楚,而且出現在三個地方(README、
> python-package README、model_zoo README):「所提供的預訓練模型僅供非商業
> 研究用途,**包含自動下載與手動下載的模型**」。商業使用需另外向 InsightFace
> 取得授權(`recognition-oss-pack@insightface.ai`)。注意 repo 根目錄**沒有
> LICENSE 檔**,這些條款只以 README 文字形式存在。

> **註 E — NudeNet 640m**(查證日期 2026-09-19)。三個事實:
>
> 1. **授權**:上游 repo 的 LICENSE 是 AGPL-3.0;`640m.onnx` 本身的 ONNX
>    metadata 也寫著 `license: AGPL-3.0 License (https://ultralytics.com/license)`
>    (Ultralytics YOLOv8 匯出時烙進去的)。**訓練資料與標註來源沒有公開**。
>    AGPL 對「只在本機跑推論的權重」課以什麼義務,法律上沒有定論;本專案
>    不代為解釋,`app/licenses.py` 的 `AGPL_3_WEIGHTS` 把 `commercial` 標成
>    `None`(不明),不是 `False`。
> 2. **本專案沒有用上游任何程式碼**:`app/nudenet.py` 是自己用 onnxruntime
>    寫的標準 YOLOv8 解碼(方形補黑邊 → 640 → NMS),只比照上游的數值慣例
>    (候選門檻 0.2、NMS 0.25 / IoU 0.45)讓結果可以和外面報告的 NudeNet 對得上。
>    權重由使用者自己按「跑 NudeNet」時下載(§2.3 釘指紋),repo 不散布。
> 3. **下載網址**:`github.com/…/releases/download/…` 那個網址會被導到登入頁
>    (該 repo 的 release 下載被門禁),只有 GitHub API 的 asset 端點加上
>    `Accept: application/octet-stream` 才給檔案 —— 所以 `MODEL["url"]` 是
>    `api.github.com/repos/notAI-tech/NudeNet/releases/assets/176832019`,
>    `downloads.fetch()` 為此多了 `headers` 參數。
>
> **2026-09-20 起是裸露判斷的正式來源。** `app/nudenet_index.py` 對每個姿態人物
> 獨立跑一次、存框,`GET /api/search` 與 `POST /api/composition/search` 的裸露篩選
> 都吃它的衍生結果。
>
> **公開發佈的定案(2026-10-20)**:本專案的程式碼維持 Apache-2.0,理由是
> (1) 推論程式碼自寫(`app/nudenet.py`),沒有使用上游任何 AGPL-3.0 程式碼;
> (2) 權重**不隨 repo 散布**,由使用者在設定頁自己按下載,預設不下載;
> (3) 下載按鈕旁會標示 AGPL-3.0。權重的 AGPL-3.0 義務(尤其是把這個服務提供給
> 別人使用時)由使用者自行判斷,不能因為「使用者自己下載」就逕自視為可商用。

> **註 F — SAM 2.1**(查證日期 2026-09-23)。
>
> 1. **授權**:HF repo `facebook/sam2.1-hiera-small`(釘死 revision
>    `ee5bba1d82bb8749febdf90f45e84b687142ba03`)的 HF API 回報
>    `license: apache-2.0`、`gated: false`。Meta 自己的 SAM2 repo 也寫明模型權重
>    與程式碼皆為 Apache-2.0:<https://github.com/facebookresearch/sam2#license>。
>    `app/licenses.py` 的 `APACHE_2` 常數即為此而設。
> 2. **下載方式**:透過 `huggingface_hub`(`snapshot_download`)下載進
>    `data/models`。依 §4 規則 2,走 hub 的模型由 hub 自己做完整性檢查,**不需要**
>    在本文件 §2 的 SHA-256 表另開一列。`app/sam2_seg.py` 仍多做一步、自己釘了
>    `model.safetensors`(184,305,280 bytes)的指紋
>    `0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60`——這是額外
>    的嚴謹,不是 §2 要求的項目。
> 3. **下載量**:約 177 MB,只抓 `*.json` 與 `model.safetensors`;這個 repo 另外
>    還帶一份 184 MB 的 `.pt`(給原始 SAM2 程式碼庫用的同一份權重),本專案不
>    下載它。
> 4. **用途邊界**:這顆模型只負責「人物輪廓」,供場景／背景軸用來取代邊界框
>    排除法,**不是**衣物分割——人物輪廓不等於衣物遮罩。歸在「選配功能」是
>    因為它跟其他選配模型一樣不會自動下載(`download()` 目前沒有任何流程會
>    隱式呼叫它),不代表 Settings 頁已經有一顆對應的啟用開關。
>
### 1.4 字型(**我們真的有散布**)

| 字型 | 授權 | 可否商用 | 著作權 |
|---|---|---|---|
| Inter | SIL OFL 1.1 | ✅ | 2016 The Inter Project Authors |
| Geist / Geist Mono | SIL OFL 1.1 | ✅ | 2024 The Geist Project Authors |
| Noto Sans TC | SIL OFL 1.1 | ✅ | The Noto Project Authors, Google Inc. |

OFL 要求每份散布的字型都附上著作權標示與完整授權原文 —— 見
[`static/vendor/fonts/OFL.txt`](../../static/vendor/fonts/OFL.txt)。四套都**沒有**
宣告 Reserved Font Name。字型可自由隨軟體散布(含商業),但不可單獨販售。

### 1.5 前端程式庫(**我們真的有散布**)

| 程式庫 | 檔案 | 授權 | 可否商用 | 來源 |
|---|---|---|---|---|
| React / ReactDOM 18.3.1 | `static/vendor/react.min.js`、`react-dom.min.js`（內含 Modernizr 3.0.0pre 片段） | MIT | ✅ | [facebook/react](https://github.com/facebook/react) |
| htm | `static/vendor/htm.js` | Apache-2.0 | ✅ | [developit/htm](https://github.com/developit/htm) |

完整著作權宣告與授權條文隨附於 [`static/vendor/LICENSES.txt`](../../static/vendor/LICENSES.txt) 與 [`NOTICE`](../../NOTICE)。

---

## 2. 權重指紋(SHA-256)

走 `huggingface_hub` 的模型由 hub 自己做完整性檢查。**不走 hub、直接下載的**
這幾個檔在這裡釘死指紋 —— 它們會被交給 `onnxruntime` 執行,而下載站是使用者
可以在「設定 → 模型下載」切換的,所以「用 HTTPS 抓來的」只能證明位元組完整
抵達,不能證明它就是上游發布的東西。

驗證由 `app/downloads.py` 的 `verify_sha256()` 執行,一共四個時機:

| 時機 | 由誰做 | 為什麼 |
|---|---|---|
| 壓縮檔改名進正式路徑**之前** | `downloads.fetch()` | zip 解析本身就是攻擊面,對不上就丟棄,壞的位元組不會落地 |
| 取出的 ONNX 搬進正式路徑**之前** | `app/pose.py`、`app/face.py` | 壓縮檔對了不代表取出的成員對 |
| 每次載入模型**之前** | `downloads.verify_installed()` | 離線模型包是手動複製進來的,完全不經過下載路徑 |
| 打包離線模型包**之前** | `scripts/pack-models.py` | 壞掉的權重不該被複製到第二台電腦上 |

清單只有一份:`downloads.pinned_weights()`。系統診斷的「驗證模型檔完整性」
(`/api/doctor?verify_weights=1`)與離線包都讀它,所以不會有一邊漏驗的情況。

### 2.1 姿態(`app/pose.py`)

| 檔案 | SHA-256 |
|---|---|
| `yolox_nano_8xb8-300e_humanart-40f6f0d0.zip` | `cd4fbef13d5325fb550e06ac70c8dc06b082f206ea24abc5bc4b1e60652a2596` |
| └ `yolox_nano.onnx`(`end2end.onnx`) | `1450966de24902b18aada1a78913d7efd8fc8dcd51bd4d0d5591476bd4a38821` |
| `rtmpose-m_…-4d3e73dd_20230605.zip` | `55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18` |
| └ `rtmpose_m.onnx` | `26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf` |
| `rtmpose-l_…-2abb7558_20230605.zip` | `5a30a83a9836b3cb0c1b036ca905eac9e21e9a5c795f5301a8f4843fb7ad76ba` |
| └ `rtmpose_l.onnx` | `6b95f37de424b77dfc439d354b7ecd08c7c058668cbd51a5a4b8b83bdc721af9` |

### 2.2 人物辨識(`app/face.py`)

| 檔案 | SHA-256 |
|---|---|
| `buffalo_l.zip` | `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` |
| └ `det_10g.onnx` | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| └ `w600k_r50.onnx` | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |

### 2.2b 兒童照片判斷(`app/minor_guard.py`)

| 檔案 | SHA-256 |
|---|---|
| `face_detection_yunet_2023mar.onnx`(232,589 bytes) | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `model.safetensors`(371,577,220 bytes) | `7e0205ae229b38817996d56b5106c6843cfa6c93eb460b43e85f8a8d2fabf90a` |
| `config.json` | `043cfa3d3ee98b2fe26db507503376dc4b336845ab2431d2712ec6360915f6e3` |
| `preprocessor_config.json` | `9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc` |

### 2.3 裸露判斷(`app/nudenet.py`)

| 檔案 | SHA-256 |
|---|---|
| `640m.onnx`(103,538,690 bytes) | `04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb` |

只有一個來源:2026-09-19 透過 GitHub API asset 端點抓取(見註 E 第 3 點);
沒有第二份獨立下載可以互相印證,所以這一筆的信心比 2.1 / 2.2 低。

### 2.3b 圖中文字(`app/ocr.py`)

| 檔案 | SHA-256 |
|---|---|
| `PP-OCRv6_det_small.onnx`(9,929,594 bytes) | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
| `PP-OCRv6_rec_small.onnx`(21,234,383 bytes) | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` |

兩個來源吻合:rapidocr 3.9.2 wheel 內 `default_models.yaml` 釘的指紋,和 2026-09-23
從 modelscope `v3.9.2` 標籤實際下載的檔案。辨識字元表(18,708 字,含繁簡中、日文假名)
內嵌在 rec 模型的 metadata,不另外下載。

### 2.4 這些指紋是怎麼來的

每一個 ONNX 的指紋都有**三個互相獨立的來源吻合**:兩份不同時間下載的既有
本機安裝(`data/` 與 `data-test/`),加上 2026-09-07 從官方主機重新抓取的
壓縮檔解出的內容。壓縮檔的指紋取自該次重新抓取。

要自己重新驗證:

```bash
curl -sL <上表的網址> -o m.zip && sha256sum m.zip
```

### 2.5 什麼時候需要更新這張表

**只有在刻意更換上游版本時。** 指紋對不上的正常解讀是「檔案有問題」,不是
「該更新指紋了」—— 除非你確認上游真的重新發布了。更新時要同步改
`app/pose.py` 的 `MODEL_SHA256` / `ONNX_SHA256`、`app/face.py` 的
`MODEL_SHA256` / `FILE_SHA256`、`app/nudenet.py` 的 `MODEL["sha256"]`、
`app/ocr.py` 的 `FILES[...]["sha256"]`,以及這份文件。
`tests/test_downloads.py` 會擋住「加了模型卻忘了釘指紋」。

---

## 3. 信任邊界

| 行為 | 說明 |
|---|---|
| **不執行遠端程式碼** | 沒有任何模型以 `trust_remote_code=True` 載入;下載回來的只有權重與設定檔。 |
| **可切換的下載站** | 「設定 → 模型下載」可改成鏡像或自訂網址。**程式永遠不會自動換站**。換站後 §2 的指紋仍然會驗;鏡像給了不同的檔案會被擋下並明講。 |
| **執行期對外連線** | 除了下載模型權重之外沒有任何對外連線。診斷頁的網路檢查是明示 opt-in,並有測試守住(mock `urlopen` 並斷言未被呼叫)。 |
| **本機綁定** | 預設綁 `127.0.0.1`。LAN 模式是 opt-in 且保留密碼保護。 |

---

## 4. 新增模型時的必填清單

1. §1 授權表加一列(授權、可否商用、來源網址),不確定就寫「未能查證」。
2. 若**不走 `huggingface_hub`**:算出 SHA-256、加進 §2、釘進程式碼裡對應的
   `*_SHA256`。`tests/test_downloads.py` 會檢查沒有漏。
3. 更新下載總量說明(README 與首次設定精靈)。
4. 授權事實寫成 `app/licenses.py` 的常數並掛進該模型的 registry
   (`"license": licenses.XXX`)。UI 的授權晶片、系統診斷與離線包驗證都吃這一份,
   不需要再改前端;`tests/test_model_licenses.py` 會擋住漏掉授權欄位的模型。
5. 走自己下載路徑的檔案,指紋只要進了 §2 與 `*_SHA256`,系統診斷與
   `scripts/pack-models.py` 就會自動涵蓋(兩邊都讀 `downloads.pinned_weights()`)。
   若新模型的檔案路徑不是由 `pose._model_path()` / `face.MODEL_DIR` 推出來的,
   要在 `pinned_weights()` 補上,`tests/test_doctor.py` 有一條測試守這件事。
6. 若授權為非商用或不明:預設**關閉**,並在 UI 上標示。
