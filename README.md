<div align="center">

<img src="static/icons/icon-192.png" width="76" height="76" alt="OwnLens icon" />

# OwnLens

**Find any photo or exact video moment on your computer by describing what happens in it. Everything stays on your drive.**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Tests](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml/badge.svg)](https://github.com/fine-drizzle/ownlens/actions/workflows/tests.yml)
![Desktop & Browser](https://img.shields.io/badge/runs%20on-Desktop%20%26%20Browser-0078d6.svg)
![Zero Setup](https://img.shields.io/badge/setup-zero%20config-3776ab.svg)
![100% Local · Zero Cloud](https://img.shields.io/badge/privacy-100%25%20local%20%C2%B7%20zero%20cloud-2ea44f.svg)

<h3>
  <a href="https://github.com/fine-drizzle/ownlens/releases">⬇ Download Release (.exe / Portable .zip)</a> · <a href="#quick-start">Run on macOS & Linux</a>
</h3>

**English** · [繁體中文](README.zh-TW.md) · [简体中文](README.zh-CN.md) · [日本語](README.ja.md)

</div>

<br />

[![Watch OwnLens 18-second overview](docs/media/ownlens-preview.gif)](docs/media/ownlens.mp4)

<sub>Click the animation to watch the full 1080p MP4 · 18-second silent overview</sub>

---

## Why OwnLens exists

Once your photos, screenshots, and videos grow past a few thousand files, everything is named `IMG_4821.jpg` or `VID_20240812.mp4`. Cloud apps want your private files uploaded to someone else's servers, self-hosted stacks take work to maintain, and classic viewers only search filenames.

OwnLens runs completely offline right on your computer. Point it at your folders, search naturally, and never worry about your original files being moved or uploaded.

| What matters | OwnLens | Cloud photo apps | Classic local viewers |
|---|---|---|---|
| **Stays 100% on your drive** | ✅ Offline, zero cloud | ❌ Uploaded remotely | ✅ Local |
| **Search by describing the scene** | ✅ English, Chinese & Japanese | ✅ Cloud-processed | ❌ Filename & date only |
| **Save & search video moments** | ✅ Jump to exact second; search by name or frame | ⚠️ Rough matches | ❌ |
| **Pause any video → instant similar** | ✅ Works at any timestamp | ❌ | ❌ |
| **Pose, clothing, scene & multi-photo mix** | ✅ Up to 5 references | ❌ | ❌ |
| **Smart filters & optional nudity filter** | ✅ Safe mode, exposure, people, dates & tags | ❌ | ❌ Basic only |
| **Smart Albums & auto-suggestions** | ✅ Auto-collect rules & suggested additions | ⚠️ Basic auto-albums | ❌ Manual |
| **Custom tags that learn from examples** | ✅ Label a few, auto-sort the rest | ❌ | ❌ Manual |

---

## What you can do

### 1. Search by memory, bookmark video moments & search all your moments

Type what you remember in plain English, Chinese, or Japanese — no manual tagging needed. Optionally turn on text search to find words printed inside screenshots, slides, and receipts too.

For videos, OwnLens drops you straight onto the matching second instead of just the file. Bookmark favorite frames or loopable clips so you can jump right back next time, and when your collection grows to hundreds or thousands of moments, search them by name *or* by describing the picture itself.

![Paused video card saving a moment and finding similar media instantly](docs/media/ui-moments-instant-search.webp)

[Guide: Video Playback, Saved Moments & Instant Search →](docs/VIDEO-AND-MOMENTS.md)

---

### 2. Pause any video for instant similarity — plus Pose, Clothing & Scene search

Pause any video at **any second** and immediately find similar photos or clips — even moments in between regular previews. You can also drag any external photo straight onto the search bar without adding it to your library.

Need something more specific than "broadly similar"? Search by **pose**, **clothing**, **background scene** (ignoring people), or **person** — or mix up to five references together, like the pose from Photo A, the background from Photo B, and the outfit from Photo C.

![Multi-reference search combining pose, scene, and outfit into ranked matches](docs/media/ui-similarity-compose.webp)

[Guide: Similarity Search, Pose, Clothing & Composition →](docs/SIMILARITY-AND-COMPOSITION.md)

---

### 3. Stackable filters, optional Nudity search & self-learning tags

Combine filters in one panel with live match counts: **people**, **headcount** (`1`, `2`, `3+`), **dates**, **folders**, **albums**, **media type** (including saved moments), and saved presets.

Turn on the optional **nudity filter** to switch to *Safe only* in one click around others, or search directly by *Not explicit*, *Explicit*, and *Fully nude*. For personal categories, label a few *yes* and *no* examples on any custom tag and let OwnLens sort the rest.

![Unified filter panel showing people, headcount, custom tags, safe mode, and smart albums](docs/media/ui-powerful-filters.webp)

[Guide: Search, Filters & Nudity Filtering →](docs/SEARCH-AND-FILTERS.md)

---

### 4. Smart Albums & automatic album suggestions

Save any filter setup as a **Smart Album** so new matching photos and videos appear inside automatically. For regular **manual albums**, once you add enough items OwnLens automatically **suggests other matching photos and videos from your library** — accept, reject, or skip in one click, and future suggestions keep getting better.

![Smart Album auto-collecting matching media alongside two suggested additions for a regular album](docs/media/ui-smart-albums-suggest.webp)

[Guide: Smart Albums, Suggestions & Custom Tags →](docs/ALBUMS-AND-TAGS.md)

---

### 5. Private, safe & ready on your phone at home

Your original folders are never altered or reorganized. OwnLens includes duplicate cleanup, a 30-day restorable trash bin, a quick-lock shortcut with idle auto-lock, and optional home Wi-Fi access so you can scan a QR code and browse comfortably from your phone. The interface ships in English, 繁體中文, 简体中文, and 日本語.

[Guide: Privacy, Desktop Features & Advanced Setup →](docs/PRIVACY-AND-SETUP.md)

---

## Documentation

Looking for shortcuts, step-by-step workflows, or advanced tuning? See the **[Documentation Hub](docs/README.md)** ([繁體中文文件](docs/zh-TW/README.md)):

| Guide | What it covers |
| --- | --- |
| [Video, Saved Moments & Instant Search](docs/VIDEO-AND-MOMENTS.md) | Bookmarks, loopable clips, searching large moment collections, any-frame similarity & shortcuts |
| [Similarity, Pose, Clothing & Composition](docs/SIMILARITY-AND-COMPOSITION.md) | Image search, pose/clothing/scene/person search, 5-slot mix, saved recipes & visual map |
| [Search, Filters & Nudity Filtering](docs/SEARCH-AND-FILTERS.md) | Natural queries, text in images, people/headcount, dates, nudity/safe mode & presets |
| [Smart Albums, Suggestions & Tags](docs/ALBUMS-AND-TAGS.md) | Dynamic rules, auto-suggested album additions, self-learning tags, duplicates & trash |
| [Privacy & Advanced Setup](docs/PRIVACY-AND-SETUP.md) | Offline privacy, quick lock, home Wi-Fi access, optional features & backups |
| [Troubleshooting](docs/TROUBLESHOOTING.md) · [Architecture](docs/ARCHITECTURE.md) · [Model Licenses](docs/MODEL-LICENSES.md) | Diagnostics, offline packs, system design & upstream licenses |

---

## Quick start

OwnLens needs roughly 3 to 5 GB of free disk space for its runtime and thumbnails. A dedicated NVIDIA GPU speeds up indexing automatically, while **CPU-only laptops work out of the box too.**

### Option A: Prebuilt release (Windows, zero setup)
1. Download **`OwnLens-Setup-<version>.exe`** (or **`OwnLens-Portable-<version>.zip`**) from [Releases](https://github.com/fine-drizzle/ownlens/releases).
2. Run the installer (or unzip anywhere you own) and open **OwnLens**.
3. Set a local password, pick optional features, and choose your media folders.

### Option B: Run from source (macOS, Linux, or any OS with Python 3.12)
```bash
git clone https://github.com/fine-drizzle/ownlens.git
cd ownlens
python -m pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8010
```
Then open `http://127.0.0.1:8010` in any browser. *(Note: `ffmpeg` is recommended for video playback and frame extraction. One-click macOS/Linux packages are on the Roadmap.)*

<details>
<summary>First-run downloads, SmartScreen, phone access, updates & backups</summary>

- **First run:** Prebuilt launchers automatically download a self-contained runtime and verified packages (~3–5 GB once). Subsequent launches take a few seconds.
- **SmartScreen notice:** Prebuilt Windows binaries are not commercially code-signed yet (*More info › Run anyway*); `.sha256` checksums are attached to every release.
- **Port conflicts:** If port `8010` is busy, the launcher picks the next available port automatically.
- **Offline machines:** Optional feature files download only when enabled, with mirror switching in **Settings** and an offline packer script (see [Troubleshooting](docs/TROUBLESHOOTING.md#model-downloads)).
- **Phone on home Wi-Fi:** Enable **Settings › General › Phone & local network access** (no restart needed) and scan the QR code for `http://ownlens.local:8010`. Allow **Private networks only** if prompted by your firewall.
- **Update & backup:** Close OwnLens and replace with the newer release. Everything stays inside `data/`; copy `data/` to back up or move computers. Uninstalling leaves `data/` and `logs/` intact.

</details>

---

## Privacy and responsible use

- **Zero cloud, zero telemetry:** Runs locally on `127.0.0.1` by default, with no update pings or analytics.
- **Always-on safety guard:** Built strictly for lawful, consensual, adult-owned media collections. A mandatory local check filters out media appearing to show minors during indexing.
- **Sensitive features stay off by default:** Face clustering and nudity filtering are disabled until you explicitly turn them on in **Settings**.
- **Clean issue reports:** Never attach personal or explicit photos to GitHub issues. Copy a plain-text summary from **Settings › Advanced › System diagnostics**.

---

## Roadmap

- [ ] **macOS (Apple Silicon) & Linux** one-click launchers and packages
- [ ] **Winget & Scoop** manifests for CLI installs
- [ ] **Code-signed Windows installer**
- [ ] **Optional Docker image** for NAS and headless home servers

Have an idea or platform request? [Open an issue](https://github.com/fine-drizzle/ownlens/issues).

---

## Under the hood and model licenses

This repository ships **no model weights**. Weights are fetched on demand when you enable a feature, and each model's upstream license governs its use. Full sources and SHA-256 digests are listed in [`docs/MODEL-LICENSES.md`](docs/MODEL-LICENSES.md).

| Model | What it powers | License | Default |
|---|---|---|---|
| SigLIP2 / OpenCLIP / DINOv2 | Multilingual semantic & visual similarity search | Apache-2.0 / MIT | On |
| RTMPose + YOLOX (MMPose) | Body pose estimation & pose similarity axis | Apache-2.0 (YOLOX detector trained on non-commercial Human-Art) | On |
| SigLIP2 age classifier, YuNet | Mandatory minor safety guard | Apache-2.0 / MIT | Always on |
| SAM 2.1 | Subject silhouettes & person-free scene axis | Apache-2.0 | Off |
| PP-OCRv6 | In-image text indexing (EN, ZH, JA) | Apache-2.0 | Off |
| InsightFace `buffalo_l` | Face clustering & person filtering | **Non-commercial research only** | Off |
| NudeNet 640m | Optional work-safe / exposure filter | **AGPL-3.0** | Off |

<details>
<summary>Architecture notes & startup environment variables</summary>

- **Backend:** FastAPI (`app/`), SQLite for metadata and tags, `float32` NumPy vector search, per-tag scikit-learn logistic regression classifiers, and a persistent background job queue.
- **Frontend:** Vanilla React + [htm](https://github.com/developit/htm) with **no build step**, served from the same process using vendored assets in `static/vendor/`.
- **Inference:** PyTorch and ONNX Runtime (CPU or CUDA), with SHA-256 verification on pinned ONNX downloads.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/POSE-SIMILARITY.md`](docs/POSE-SIMILARITY.md), [`docs/I18N.md`](docs/I18N.md), and the [documentation index](docs/README.md).

| Variable | Default | Purpose |
|---|---|---|
| `LIS_DATA_DIR` | `./data` | Folder for database, thumbnails, and cached models |
| `LIS_CLIP_MODEL` | `ViT-B-16-SigLIP2` | Initial semantic search model architecture |
| `LIS_CLIP_PRETRAINED` | `webli` | Initial semantic search weights tag |
| `LIS_VISUAL_MODEL` | `dinov2-base` | Initial visual-similarity model |

</details>

---

## Contributing and license

- **Diagnostics:** **Settings › Advanced › System diagnostics** or [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md).
- **Contributing:** Read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- **Security:** Report vulnerabilities privately following [SECURITY.md](SECURITY.md).
- **License:** Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
