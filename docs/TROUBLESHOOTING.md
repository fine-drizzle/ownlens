# Troubleshooting

Start with **Settings → Advanced → System diagnostics**. It runs a self-check of Python,
GPU/CPU, ffmpeg, folder permissions, disk space, downloaded model files, the database
and the install record, and produces a plain-text report (**Copy diagnostic report**)
to paste into a bug report. It makes no network request unless you press
**Include network test**.

For scripts and monitoring there is also an unauthenticated `GET /healthz`, which
answers `{"status": "ok"}` once the server is up.

## Installation

**Where is the log?** Every install step is written to `logs\install.log`. Attach it
when you report an installation problem.

**The install was interrupted.** Just run `run.bat` again. The environment is only marked
ready after it has been verified, so an interrupted install is repaired on the next
start instead of being left half-working.

**I want a clean reinstall.** Close the program, delete the `.venv` folder and run
`run.bat` again. Your library in `data/` is not touched.

**"Other windows of this program are still running".** The installer refuses to update
packages that a running copy of the program has locked, because replacing half of them
breaks the environment. Close the other windows (or let the installer end them when it
asks), then run `run.bat` again.

**Common causes of failed downloads:** no internet connection, a company or school
firewall or proxy, or a full disk. The message in the console and in the log names the
cause.

**The installer stops because a downloaded package does not match its fingerprint
(SHA256).** Every package version and its fingerprint are recorded in
`requirements.lock`, and the installer checks each download against it. A mismatch
means the file changed on its way to your computer, most often because a company or
school proxy rewrites downloads, so the installer refuses to use it. Run `run.bat`
again on another network; if it keeps happening, report it with `logs\install.log`.

## GPU or CPU

The installer reads your graphics driver and installs the matching PyTorch build:
NVIDIA cards get a CUDA build (the wheel bundles its own CUDA runtime, so no CUDA
Toolkit is needed); anything else gets the CPU build. The diagnostics page shows which
one is in use.

If you change graphics cards or update the driver, run **`install-gpu.bat`** to
re-detect and reinstall PyTorch. To force the CPU build, run `install-gpu.bat cpu` from
a terminal.

## The browser does not open, or shows "cannot connect"

- The launcher opens the browser only after the server is listening. On the very first
  run this can take a while; watch the console window.
- If port 8010 is unavailable — Hyper-V, WSL2 and Docker Desktop often reserve whole
  ranges of ports — the launcher picks the next free port automatically. Look for the
  line with `http://127.0.0.1:<port>` in the console and open that address.
- Closing the console window stops the server.

## Model downloads

Weights are downloaded the first time you enable each model. Before downloading, the
setup wizard and the settings page show how much the selection needs and how much disk
space is free. Interrupted downloads resume, transient failures are retried, and every
failure names its cause.

**The download hosts are blocked on my network.** In **Settings → Model downloads** you
can switch to a mirror. This is always an explicit choice; the program never switches
hosts on its own. Downloaded files are still checked against their pinned SHA-256
fingerprints, so a mirror that serves different files is rejected.

**This computer cannot reach the internet at all.** Build an offline model pack on a
computer that can:

1. On a computer with the same program, enable the models you need and let them
   download.
2. Run `.venv\Scripts\python.exe scripts\pack-models.py`. It verifies the weights and
   writes `dist\lis-models-YYYYMMDD.zip`.
3. Copy the zip to the offline computer and extract it into the program folder, so that
   `data\models\` is filled in.

Files copied in by hand are verified before every load. You can also re-check them at
any time with **Settings → Advanced → System diagnostics → Verify model file
integrity**, which names any file that no longer matches.

## Phone access on the local network

- Enable **Settings → General → Phone & local network access**. The phone must be on the
  same Wi-Fi network; once enabled, future normal launches keep LAN access on automatically.
- If Windows asks whether to allow the program through the firewall, allow it on
  **private** networks only.
- Use the stable `http://ownlens.local:8010` address and add it to your phone's Home Screen
  so you do not need to re-scan the QR code when your PC's IP changes. If your phone or
  router does not resolve `.local`, pick the fallback IP option in Settings.
- After changing Wi-Fi networks, click **Refresh network** in Settings to update the
  listener and QR code immediately without restarting.
- Do not forward the port from your router to the internet; this setup is not meant to
  be exposed publicly.

## Reporting a problem

Open an issue with the diagnostics report and, for installation problems,
`logs\install.log`. Never attach explicit images or images of real people; describe the
problem in words, or use screenshots with placeholder images.
