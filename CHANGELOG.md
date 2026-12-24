# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/). While the version is 0.x, minor
releases may change behaviour or the database schema; the database is always backed
up to `data/backups/` before it is upgraded.

## [Unreleased]

## [0.1.0] - 2026-12-23

First public release of OwnLens.

### Added
- One-click Windows setup (`run.bat`), standalone desktop window mode (`run.bat desktop`),
  per-user Inno Setup Windows installer (`OwnLens-Setup-0.1.0.exe`), and portable zip
  (`OwnLens-Portable-0.1.0.zip`), with minimize-to-tray, timed auto-lock after minimizing,
  and a configurable global lock hotkey.
- Reproducible environment bootstrap via uv with automatic CPU or NVIDIA CUDA PyTorch,
  SHA-256-verified dependency lock (`requirements.lock`), resumable model downloads with
  mirrors, an offline model pack, and a diagnostics page with a copyable report.
- Multilingual semantic search powered by `SigLIP2-B16` (default primary model), visual
  similarity powered by `dinov2-base` (default visual model), and composition search with
  up to five reference images and saved search recipes.
- Pose similarity, scene and clothing-coverage axes, optional person silhouettes (SAM 2.1),
  optional exposure filters (NudeNet), and optional text-in-image search (PP-OCRv6).
- Hierarchical tags, per-tag classifiers with active-learning labeling, albums, smart
  albums, duplicate review, an automatic-suggestion review queue, and a 30-day trash.
- Optional people recognition (InsightFace) with conservative face-matching thresholds
  (rejecting weak, tiny, blurry, or strongly turned detections and skipping unaligned faces),
  explore map, and video support with adaptive frame sampling, chapters, searchable frames,
  saved moments, and instant similarity from any paused timestamp.
- A mandatory guard that keeps images appearing to show minors out of the library.
- Opt-in, password-protected LAN access for phones in **Settings → General**, with a
  persistent toggle, built-in QR code, local address discovery, home-screen installation,
  and exponential backoff on failed logins.
- HTTP security response headers (`X-Content-Type-Options`, `X-Frame-Options`,
  `Referrer-Policy`), `Host`-header DNS-rebinding guard, authentication middleware enforced
  before blocked-video checks, disabled public `/openapi.json` exposure, HTML-escaped
  desktop startup errors, and full third-party frontend vendor license notices
  (`static/vendor/LICENSES.txt`).
- Custom in-app confirm/prompt dialogs, improved mobile UI completeness, modal
  accessibility, hit-target sizing, light-theme WCAG contrast, and optional numeric search
  scores.
- Interface and documentation in English, Traditional Chinese, Simplified Chinese, and
  Japanese.
