**English** · [繁體中文](zh-TW/MODEL-LICENSES.md) · [Documentation Index](README.md)

# Model Licenses, Sources, and Weight Fingerprints

> This document serves two purposes: (1) to let users know **what they are downloading and what they are allowed to do with it**;
> (2) to give maintainers a required checklist when adding new models.
>
> **This is not legal advice.** Before using anything commercially, verify the terms yourself—especially the rows marked "non-commercial" or "unknown license" below.
>
> Last verified: 2026-09-10 (NudeNet: 2026-09-19; SAM 2.1 and PP-OCRv6: 2026-09-23; minor-photo guard: 2026-10-05).

---

## 0. Who Is Bound by What

This project **does not distribute any model weights** — the code simply downloads them onto the user's machine.
This matters greatly for how licensing obligations are allocated:

| | Bound Party |
|---|---|
| Model weight licenses (MIT / Apache-2.0 / non-commercial) | **The user.** Their machine is the one copying and using the weights, not this repository. |
| Licenses of libraries linked by the code we actually distribute (OpenCLIP MIT, MMPose/mmdeploy/rtmlib Apache-2.0) | **This project.** Retain `NOTICE` and copyright notices. |
| Frontend libraries in `static/vendor/` (React, ReactDOM, htm) | **This project.** Third-party JS distributed with the repo; full license texts and copyright notices are in [`static/vendor/LICENSES.txt`](../static/vendor/LICENSES.txt) and [`NOTICE`](../NOTICE). |
| The four fonts in `static/vendor/fonts/` | **This project.** Third-party font assets distributed with the repo, so OFL notice obligations do fall on us — license text is in [`static/vendor/fonts/OFL.txt`](../static/vendor/fonts/OFL.txt). |

Accordingly, the README's job is to **disclose accurately**, not to assume obligations on the user's behalf.

---

## 1. License Matrix

### 1.1 Search and Vision (used by default)

| Model | Purpose | License | Commercial Use | Source |
|---|---|---|---|---|
| `open_clip_torch` (library) | CLIP inference | MIT | ✅ | [github](https://github.com/mlfoundations/open_clip) |
| `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | Semantic search (smaller) | MIT | ✅ (see Note A) | [HF](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) |
| `laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K` (registry key `ViT-L-14`) | Semantic search (highest quality) | MIT | ✅ (see Note A) | [HF](https://huggingface.co/laion/CLIP-ViT-L-14-DataComp.XL-s13B-b90K) |
| `timm/ViT-B-16-SigLIP2` | **Default** semantic search (multilingual) | Apache-2.0 | ✅ | [HF](https://huggingface.co/timm/ViT-B-16-SigLIP2) |
| `facebook/dinov2-small` | Visual similarity, scene/clothing axes (legacy compatibility) | Apache-2.0 | ✅ | [HF](https://huggingface.co/facebook/dinov2-small) |
| `facebook/dinov2-base` | **Default** visual similarity, scene/clothing axes | Apache-2.0 | ✅ | [HF](https://huggingface.co/facebook/dinov2-base) |

> **Note A** — The model cards for both LAION-released checkpoints state that "any deployed use case, commercial or not, is currently out of scope," and list surveillance and facial recognition as **always** out of scope. This is an **author recommendation** in the model card, not a condition in the MIT license — MIT itself places no field-of-use restrictions. Both facts are stated here verbatim so you can decide for yourself. The training datasets (`ViT-B-*` on LAION-2B, `ViT-L-14` on DataComp-1B) are unfiltered web-scraped data; their dataset terms are separate from the weight licenses.

### 1.2 Pose (enabled by default)

| Model | Purpose | License | Commercial Use | Source |
|---|---|---|---|---|
| RTMPose `rtmpose-l` / `rtmpose-m` | Keypoints | MMPose project is Apache-2.0 (weights not separately declared) | ⚠️ see Note B | [mmpose](https://github.com/open-mmlab/mmpose) |
| YOLOX `yolox_nano_8xb8-300e_humanart` | **Default** person bounding-box detection | Code Apache-2.0; **weights trained on a non-commercial dataset** | ⚠️ **see Note C** | [mmpose](https://github.com/open-mmlab/mmpose) |
| `rtmlib` (library) | ONNX inference wrapper | Apache-2.0 | ✅ | [rtmlib](https://github.com/Tau-J/rtmlib) |

> **Note B** — MMPose only states "this project is released under Apache 2.0" and **does not distinguish between code and weights**, nor does download.openmmlab.com carry a separate terms page. Treating the weights as Apache-2.0 is a reasonable reading, but no authoritative source states it explicitly. The training set `body7` mixes AI Challenger, MS COCO, CrowdPose, MPII, sub-JHMDB, Halpe, and PoseTrack18; among those, only COCO's annotation license (CC BY 4.0) could be confirmed. The rest could not be verified, so do not simply assume commercial usability.
>
> **Note C** — ⚠️ **This is a path enabled by default and deserves special attention.** The YOLOX detector is trained on **Human-Art**, which explicitly licenses **non-commercial use only** (downloading requires submitting a license form whose terms specify non-commercial use and prohibit private redistribution). Whether a dataset's non-commercial restriction carries over to weights trained on it is legally unsettled, but the exposure is real. In commercial contexts, switch to another detector or verify independently.

### 1.2b Minor-Photo Guard (mandatory, added 2026-10-05; `app/minor_guard.py`)

| Model | Purpose | License | Commercial Use | Source |
|---|---|---|---|---|
| `prithivMLmods/Age-Classification-SigLIP2` (revision `b41e62c`) | Face age classification; downloads ~355 MB on first scan | Apache-2.0 (declared for both model and dataset; **dataset does not state photo provenance**) | ⚠️ see caveat | [HF](https://huggingface.co/prithivMLmods/Age-Classification-SigLIP2) |
| OpenCV Model Zoo YuNet `face_detection_yunet_2023mar.onnx` (commit `f12e127`) | Face detection, ~230 KB; inferred via `cv2.FaceDetectorYN` | MIT | ✅ | [opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) |

> Face detection deliberately does **not** reuse InsightFace `buffalo_l` (non-commercial research only): this feature is mandatory, so every user downloads it, and under §4 rule 6 it cannot use weights that require licensing caveats.

### 1.3 Optional Features (disabled by default)

| Model | Purpose | License | Commercial Use | Source |
|---|---|---|---|---|
| InsightFace `buffalo_l` | Face / person recognition | Code MIT; **weights for non-commercial research only** | ❌ **Non-commercial** | [insightface](https://github.com/deepinsight/insightface) |
| NudeNet `640m.onnx` (v3.4) | Canonical source for nudity detection (since 2026-09-20): per-person index of 18 exposed/covered box classes, powering nudity filters in search and composition search | **AGPL-3.0** (self-declared in model file metadata; matches repo LICENSE) | ❓ see Note E | [release](https://github.com/notAI-tech/NudeNet/releases/tag/v3.4-weights) · [LICENSE](https://raw.githubusercontent.com/notAI-tech/NudeNet/v3/LICENSE) |
| `facebook/sam2.1-hiera-small` (SAM 2.1, added 2026-09-23) | Person silhouettes for scene/background axes, replacing bounding-box exclusion (not clothing segmentation; see Note F) | Apache-2.0 | ✅ | [HF](https://huggingface.co/facebook/sam2.1-hiera-small) · [LICENSE](https://github.com/facebookresearch/sam2#license) |
| PP-OCRv6 small det + rec (ONNX export from RapidOCR 3.9.2, added 2026-09-23) | In-image text search (`app/ocr.py`, `app/ocr_index.py`); downloaded only when clicking "Build Index", ~30 MB | Apache-2.0 (both PaddleOCR and RapidOCR; weights not separately declared) | ✅ | [RapidOCR Model Repo](https://www.modelscope.cn/models/RapidAI/RapidOCR) · [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) |

> **InsightFace** states its restriction very clearly in three places (README, python-package README, model_zoo README): "The provided pre-trained models are available for non-commercial research purposes only, **including both auto-downloaded and manually downloaded models**." Commercial use requires a separate license from InsightFace (`recognition-oss-pack@insightface.ai`). Note that the repo root has **no `LICENSE` file**; these terms appear solely as README prose.

> **Note E — NudeNet 640m** (verified 2026-09-19). Three facts:
>
> 1. **License**: The upstream repo's LICENSE is AGPL-3.0; `640m.onnx` itself also embeds `license: AGPL-3.0 License (https://ultralytics.com/license)` in its ONNX metadata (stamped by Ultralytics YOLOv8 during export). **Training data and annotation sources are not public.** What obligations AGPL imposes on "weights run only for local inference" is legally unsettled; this project does not interpret it on your behalf. `AGPL_3_WEIGHTS` in `app/licenses.py` sets `commercial` to `None` (unknown), not `False`.
> 2. **This project uses zero upstream code**: `app/nudenet.py` is a clean-room standard YOLOv8 decoder written with `onnxruntime` (square letterbox → 640 → NMS), matching only the upstream numerical conventions (candidate threshold 0.2, NMS 0.25 / IoU 0.45) so results align with published NudeNet reports. The weights are downloaded only when the user clicks "Run NudeNet" (fingerprints pinned in §2.3) and are not distributed in this repo.
> 3. **Download URL**: The `github.com/…/releases/download/…` URL redirects to a login page (release downloads on that repo are gated). Only the GitHub API asset endpoint with `Accept: application/octet-stream` serves the file — so `MODEL["url"]` is `api.github.com/repos/notAI-tech/NudeNet/releases/assets/176832019`, and `downloads.fetch()` gained a `headers` parameter for this reason.
>
> **Canonical source for nudity detection since 2026-09-20.** `app/nudenet_index.py` runs once per detected pose person and stores the boxes; nudity filters in both `GET /api/search` and `POST /api/composition/search` consume its derived outputs.
>
> **Public release decision (2026-10-20)**: This project's code remains Apache-2.0 because: (1) the inference code is self-written (`app/nudenet.py`) and uses no upstream AGPL-3.0 code; (2) the weights are **not distributed with the repo** — users download them explicitly from the Settings page, and they are not downloaded by default; (3) the download button is labeled AGPL-3.0. Users must evaluate the weights' AGPL-3.0 obligations themselves (especially if offering this service to others) rather than assuming commercial usability just because the user triggers the download.

> **Note F — SAM 2.1** (verified 2026-09-23).
>
> 1. **License**: The HF API for `facebook/sam2.1-hiera-small` (pinned to revision `ee5bba1d82bb8749febdf90f45e84b687142ba03`) reports `license: apache-2.0` and `gated: false`. Meta's own SAM2 repo also explicitly states that both model weights and code are Apache-2.0: <https://github.com/facebookresearch/sam2#license>. The `APACHE_2` constant in `app/licenses.py` exists for this.
> 2. **Download method**: Downloaded into `data/models` via `huggingface_hub` (`snapshot_download`). Under §4 rule 2, models fetched through the hub are integrity-checked by the hub itself and **do not need** a separate row in §2's SHA-256 table. `app/sam2_seg.py` still goes a step further and pins `model.safetensors` (184,305,280 bytes) to `0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60` — that is extra rigor, not a §2 requirement.
> 3. **Download size**: ~177 MB; fetches only `*.json` and `model.safetensors`. The repo also carries a 184 MB `.pt` file (the same weights for the original SAM2 codebase), which this project does not download.
> 4. **Scope boundary**: This model handles **person silhouettes only**, replacing bounding-box exclusion for the scene/background axes. It is **not** clothing segmentation — a person silhouette is not a clothing mask. It is listed under "Optional Features" because, like other optional models, it is never auto-downloaded (no flow currently calls `download()` implicitly); that does not imply a corresponding toggle already exists on the Settings page.

### 1.4 Fonts (**actually distributed by us**)

| Font | License | Commercial Use | Copyright |
|---|---|---|---|
| Inter | SIL OFL 1.1 | ✅ | 2016 The Inter Project Authors |
| Geist / Geist Mono | SIL OFL 1.1 | ✅ | 2024 The Geist Project Authors |
| Noto Sans TC | SIL OFL 1.1 | ✅ | The Noto Project Authors, Google Inc. |

The OFL requires every distributed font to include its copyright notice and full license text — see [`static/vendor/fonts/OFL.txt`](../static/vendor/fonts/OFL.txt). None of the four fonts declare a Reserved Font Name. They may be freely redistributed with software (including commercially), but may not be sold standalone.

### 1.5 Frontend Libraries (**actually distributed by us**)

| Library | Files | License | Commercial Use | Source |
|---|---|---|---|---|
| React / ReactDOM 18.3.1 | `static/vendor/react.min.js`, `react-dom.min.js` (contains Modernizr 3.0.0pre snippet) | MIT | ✅ | [facebook/react](https://github.com/facebook/react) |
| htm | `static/vendor/htm.js` | Apache-2.0 | ✅ | [developit/htm](https://github.com/developit/htm) |

Full copyright notices and license texts are included in [`static/vendor/LICENSES.txt`](../static/vendor/LICENSES.txt) and [`NOTICE`](../NOTICE).

---

## 2. Weight Fingerprints (SHA-256)

Models fetched through `huggingface_hub` are integrity-checked by the hub itself. The files below, which are **downloaded directly without going through the hub**, have their fingerprints pinned here — they are handed directly to `onnxruntime` for execution, and the download mirror can be changed under "Settings → Model Downloads". HTTPS therefore only proves that bytes arrived intact in transit, not that they match what upstream published.

Verification is performed by `verify_sha256()` in `app/downloads.py` at four checkpoints:

| Checkpoint | Performed By | Why |
|---|---|---|
| **Before** renaming a downloaded archive to its final path | `downloads.fetch()` | Archive parsing itself is an attack surface; mismatches are discarded so bad bytes never land on disk. |
| **Before** moving an extracted ONNX file to its final path | `app/pose.py`, `app/face.py` | A valid archive does not guarantee valid extracted members. |
| **Before** every model load | `downloads.verify_installed()` | Offline model packs are copied in manually and bypass the download path completely. |
| **Before** packing an offline model bundle | `scripts/pack-models.py` | Corrupted weights should never be copied onto a second machine. |

There is a single source of truth: `downloads.pinned_weights()`. Both the Doctor diagnostic check ("Verify model file integrity", `/api/doctor?verify_weights=1`) and offline bundle packing read from it, so neither side can miss a file.

### 2.1 Pose (`app/pose.py`)

| File | SHA-256 |
|---|---|
| `yolox_nano_8xb8-300e_humanart-40f6f0d0.zip` | `cd4fbef13d5325fb550e06ac70c8dc06b082f206ea24abc5bc4b1e60652a2596` |
| └ `yolox_nano.onnx` (`end2end.onnx`) | `1450966de24902b18aada1a78913d7efd8fc8dcd51bd4d0d5591476bd4a38821` |
| `rtmpose-m_…-4d3e73dd_20230605.zip` | `55b81170e236040b59fc792ad0a8315301ac4c079a3bdb1095d838aad3088d18` |
| └ `rtmpose_m.onnx` | `26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf` |
| `rtmpose-l_…-2abb7558_20230605.zip` | `5a30a83a9836b3cb0c1b036ca905eac9e21e9a5c795f5301a8f4843fb7ad76ba` |
| └ `rtmpose_l.onnx` | `6b95f37de424b77dfc439d354b7ecd08c7c058668cbd51a5a4b8b83bdc721af9` |

### 2.2 Face / Person Recognition (`app/face.py`)

| File | SHA-256 |
|---|---|
| `buffalo_l.zip` | `80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f` |
| └ `det_10g.onnx` | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| └ `w600k_r50.onnx` | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |

### 2.2b Minor-Photo Guard (`app/minor_guard.py`)

| File | SHA-256 |
|---|---|
| `face_detection_yunet_2023mar.onnx` (232,589 bytes) | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |
| `model.safetensors` (371,577,220 bytes) | `7e0205ae229b38817996d56b5106c6843cfa6c93eb460b43e85f8a8d2fabf90a` |
| `config.json` | `043cfa3d3ee98b2fe26db507503376dc4b336845ab2431d2712ec6360915f6e3` |
| `preprocessor_config.json` | `9b36b57ebaf20f09bf4c22100ccc21877ea6bfe5aead0c00c59f8af8ccefacfc` |

### 2.3 Nudity Detection (`app/nudenet.py`)

| File | SHA-256 |
|---|---|
| `640m.onnx` (103,538,690 bytes) | `04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb` |

Single source only: fetched on 2026-09-19 via the GitHub API asset endpoint (see Note E, item 3). There is no second independent download to cross-check against, so confidence for this entry is lower than for §2.1 / §2.2.

### 2.3b In-Image Text (`app/ocr.py`)

| File | SHA-256 |
|---|---|
| `PP-OCRv6_det_small.onnx` (9,929,594 bytes) | `090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f` |
| `PP-OCRv6_rec_small.onnx` (21,234,383 bytes) | `6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884` |

Two independent sources agree: the fingerprints pinned in `default_models.yaml` inside the `rapidocr` 3.9.2 wheel, and the files downloaded on 2026-09-23 from the ModelScope `v3.9.2` tag. The character dictionary (18,708 characters, including Traditional/Simplified Chinese and Japanese kana) is embedded in the rec model's metadata and is not downloaded separately.

### 2.4 Where These Fingerprints Came From

Every ONNX fingerprint was confirmed by **three independent sources**: two existing local installations downloaded at different times (`data/` and `data-test/`), plus the contents extracted from archives re-fetched from the official hosts on 2026-09-07. The archive fingerprints come from that re-fetch.

To re-verify yourself:

```bash
curl -sL <URL from the table above> -o m.zip && sha256sum m.zip
```

### 2.5 When This Table Should Be Updated

**Only when intentionally upgrading to a new upstream version.** The normal interpretation of a fingerprint mismatch is "the file is corrupt or tampered with," not "time to update the hash" — unless you have confirmed that upstream genuinely republished it. When updating, change all of these together: `MODEL_SHA256` / `ONNX_SHA256` in `app/pose.py`, `MODEL_SHA256` / `FILE_SHA256` in `app/face.py`, `MODEL["sha256"]` in `app/nudenet.py`, `FILES[...]["sha256"]` in `app/ocr.py`, and this document. `tests/test_downloads.py` blocks adding a model without pinning its fingerprint.

---

## 3. Trust Boundaries

| Behavior | Details |
|---|---|
| **No remote code execution** | No model is loaded with `trust_remote_code=True`; only weights and config files are downloaded. |
| **Switchable download mirror** | "Settings → Model Downloads" can be pointed at a mirror or custom URL. **The application never switches mirrors automatically.** §2 fingerprints are still verified after switching; if a mirror serves a different file, it is rejected with a clear error. |
| **Runtime outbound connections** | There are no outbound network connections other than downloading model weights. The network check on the Doctor page is explicitly opt-in and guarded by a test (which mocks `urlopen` and asserts it was never called). |
| **Localhost binding** | Binds to `127.0.0.1` by default. LAN mode is opt-in and remains password-protected. |

---

## 4. Required Checklist When Adding a Model

1. Add a row to the §1 license matrix (license, commercial usability, source URL). If uncertain, write "unverified."
2. If **not fetched via `huggingface_hub`**: compute its SHA-256, add it to §2, and pin it in the corresponding `*_SHA256` constant in code. `tests/test_downloads.py` enforces that nothing is missed.
3. Update download size documentation (README and first-run setup wizard).
4. Record the license facts as a constant in `app/licenses.py` and attach it to the model's registry entry (`"license": licenses.XXX`). The UI license chip, Doctor diagnostics, and offline pack verification all read from this single source, so no frontend edits are needed; `tests/test_model_licenses.py` blocks any model missing a license field.
5. For files using their own download path, once their fingerprint is in §2 and `*_SHA256`, Doctor diagnostics and `scripts/pack-models.py` cover them automatically (both read `downloads.pinned_weights()`). If a new model's path is not derived from `pose._model_path()` / `face.MODEL_DIR`, add it to `pinned_weights()`; a test in `tests/test_doctor.py` guards this.
6. If the license is non-commercial or unknown: **default it to off** and label it clearly in the UI.
