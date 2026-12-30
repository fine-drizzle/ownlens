**English** · [繁體中文](zh-TW/PRIVACY-AND-SETUP.md) · [Documentation Index](README.md)

# Privacy, Desktop Features, LAN Access & Model Setup

OwnLens is built for personal media libraries you never want uploaded to a cloud server. Everything runs locally inside a single self-contained folder on your computer.

---

## Local-First Privacy & Safety Architecture

- **Loopback only by default:** The server binds strictly to `127.0.0.1` (default port `8010`, automatically picking the next free port if WSL2, Hyper-V, or Docker reserves it).
- **Zero telemetry, zero update pings:** OwnLens never phones home. It connects to the internet only during first-run runtime setup or when you explicitly download a model or switch mirrors inside **Settings**.
- **Non-destructive storage:** Your original photo and video folders are never modified, renamed, or moved behind your back. Thumbnails, SQLite database, indexes, saved moment copies, trash, and downloaded weights live cleanly inside `data/`.
- **Always-on minor safety guard:** OwnLens is designed strictly for lawful, consensual, adult-owned personal media collections. A mandatory local guard checks newly indexed images and sampled video frames and blocks any media appearing to show minors.
- **Sensitive models stay off by default:** Face clustering (`InsightFace buffalo_l`) and nudity/exposure filtering (`NudeNet 640m`) are disabled out of the box and never download weights until you opt in.

---

## Desktop Window & Quick Lock

Running the standalone desktop app (`OwnLens.exe` or `run.bat desktop` on Windows) opens OwnLens inside its own window instead of a browser tab (on macOS/Linux, run the server from source and open it in any browser):
- **Minimize to system tray:** Keep OwnLens tucked quietly in the Windows notification area for instant reopen.
- **Password protection & idle auto-lock:** Lock the UI back to the password screen automatically after a period of inactivity.
- **Global lock hotkey:** Trigger an instant lock screen from anywhere when someone walks by your desk.

---

## Phone & Home Wi-Fi Access (LAN Mode)

Browse your indexed library comfortably from a phone or tablet on the same home Wi-Fi—no cloud sync needed:

1. Open **Settings → General → Phone & local network access**.
2. Toggle **Allow devices on the local network** on. It takes effect immediately **without restarting** and remembers your choice on future normal launches.
3. Scan the built-in QR code (stable address: `http://ownlens.local:8010`) and sign in with your OwnLens password.
4. *(Recommended)* Use your mobile browser's **Add to Home Screen** option for one-tap app-like access.
5. If Windows Firewall asks for permission, allow **Private networks only**. Never allow Public networks and never forward the port to the public internet.

> Switching Wi-Fi networks? Click **Refresh network** in Settings to update the listener and QR code without restarting. If your router does not resolve `.local` names, pick the fallback IP option shown in Settings. See [Troubleshooting](TROUBLESHOOTING.md#phone-access-on-the-local-network) for more tips.

---

## Optional AI Models, Recipes & Performance

No AI weights are bundled in the repository. Enable optional features inside **Settings** whenever you need them:

| Feature | Model | Notes |
| --- | --- | --- |
| Semantic search (default on) | SigLIP2 (`ViT-B-16-SigLIP2` / `webli`) | Multilingual EN / ZH / JA out of the box. |
| Visual similarity (default on) | DINOv2 (`dinov2-base`) | Powers Overall, Scene, and Clothing visual comparisons. |
| Body pose (default on) | RTMPose (`rtmpose_l` default) + YOLOX | Configurable in `config/pose_config.yaml` (`rtmpose_m` is faster on CPU). |
| Text in image (opt-in) | PP-OCRv6 | Recognizes English, Chinese, and Japanese text in screenshots & photos. |
| Face clustering (opt-in) | InsightFace `buffalo_l` | Non-commercial research license; powers **People** & **Person** slot. |
| Nudity / exposure (opt-in) | NudeNet 640m | AGPL-3.0; powers Safe/Sensitive filter & improves clothing crop localization. |
| Contour silhouettes (opt-in) | SAM 2.1 | Upgrades **Scene** masking (and optional person-cutout recipes for **Clothing** and **Coverage**). |

### Model Residency (RAM / VRAM Control)
Under **Settings**, you can choose how models stay in memory:
- **Keep loaded** — fastest repeated searches.
- **Unload after idle** — frees RAM/VRAM after a configurable number of minutes (1–1440).
- **Load on demand** — lowest resting memory footprint.

### GPU / CPU & Offline Installs
- **NVIDIA GPU auto-detection:** First-run setup detects your driver and installs CUDA-enabled PyTorch (no separate CUDA Toolkit required). After changing GPUs or drivers, run **`install-gpu.bat`** (or **`install-gpu.bat cpu`** to force CPU mode).
- **Download mirrors & offline packs:** Switch download hosts explicitly in **Settings → Model downloads** (SHA-256 verification remains enforced). For air-gapped PCs, pack verified weights on an online PC with `.venv\Scripts\python.exe scripts\pack-models.py`—see [Troubleshooting](TROUBLESHOOTING.md#model-downloads).

---

## Backups, Updates, Uninstalling & Environment Variables

- **Update:** Close OwnLens and run the newer installer (or extract the newer portable ZIP over the same folder). Your `data/` folder is preserved, and the database is automatically backed up to `data/backups/` before schema migrations.
- **Back up / move to a new PC:** Copy the `data/` folder. Original media stays untouched.
- **Uninstall:** Remove from Windows **Installed Apps** or delete the portable directory. The uninstaller intentionally leaves `data/` and `logs/` intact so your library is never wiped accidentally.
- **Diagnostics:** Open **Settings → Advanced → System diagnostics** for a copyable, network-free health report (Python, GPU/CPU, ffmpeg, permissions, disk space, model integrity, DB status).

### Optional Startup Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `LIS_DATA_DIR` | `./data` | Directory for SQLite database, thumbnails, saved moments, and cached models |
| `LIS_CLIP_MODEL` | `ViT-B-16-SigLIP2` | Initial semantic search model architecture |
| `LIS_CLIP_PRETRAINED` | `webli` | Initial semantic search weights tag |
| `LIS_VISUAL_MODEL` | `dinov2-base` | Initial visual similarity model |
| `LIS_JOB_WORKERS` | `3` | Maximum background worker threads for indexing & jobs |

---

## Related Guides
- [Architecture](ARCHITECTURE.md) — process boundaries, storage layout, and frontend structure.
- [Model licenses](MODEL-LICENSES.md) — full upstream sources, licenses, and SHA-256 digests.
- [Troubleshooting](TROUBLESHOOTING.md) — installation, GPU, offline packs, and LAN fixes.
- [Internationalization](I18N.md) — UI languages and translation workflow.
