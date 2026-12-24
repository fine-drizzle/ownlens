# Contributing to OwnLens

Thanks for considering a contribution. This is a small project with a single
maintainer, so reviews and replies are best-effort. Reading this page first
will save both of us time.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
Security problems do not go in public issues; see [SECURITY.md](SECURITY.md).
Find the current guides in the [documentation index](docs/README.md).

## Before you start

- **Open an issue first for anything non-trivial** (a new feature, a new model,
  a change to the UI, a change to the database schema, anything that touches
  installation or authentication). Typo fixes and small, obvious bug fixes can go
  straight to a pull request.
- **Windows 10/11 is the supported platform.** The launchers (`run.bat`,
  `scripts/setup.ps1`) are Windows-only. Patches that keep the Python code
  portable are welcome, but I cannot test other platforms and will not promise
  support for them.
- The project is for lawful, consensual, adult-owned private media. Features
  whose main purpose is surveillance, identifying people against their will, or
  anything involving minors will not be accepted. The minor guard (images that
  look like children are kept out of the library) is mandatory and must not gain
  an off switch.

## Development setup

You do not need to install Python or CUDA yourself; nor should the project ever
ask users to.

1. Clone the repository and double-click `run.bat` (or run it from a terminal).
   On first run it creates `.venv/` (and `.uv/`) inside the project folder and
   starts the server. This downloads roughly 3-5 GB the first time, most of it
   PyTorch. Every launcher goes through `scripts/setup.ps1`, so the install
   logic lives in exactly one place. The install log is `logs\install.log`.
2. Install the development dependencies into that environment. The environment
   is created by uv and has no `pip` of its own, so use the uv that `run.bat`
   downloaded into `.uv\` (or `uv` itself, if you already had it on `PATH`; the
   installer then uses that one and creates no `.uv\` folder):

   ```
   .uv\uv.exe pip install --python .venv\Scripts\python.exe -r requirements-dev.txt -c requirements.lock
   ```

   (`requirements-dev.txt` contains only pytest and httpx; the runtime packages
   are already there from `run.bat`. Do not reinstall `requirements.txt` by hand:
   on an NVIDIA machine that puts the CPU `onnxruntime` back over the GPU one.
   `-c requirements.lock` gives you the same pinned versions as everyone else, see
   [Updating dependencies](#updating-dependencies).)
3. Run the Python tests:

   ```
   .venv\Scripts\python -m pytest
   ```

   Tests that need a database get an isolated one under pytest's `tmp_path`
   (the `app_db` fixture); never point a test at your real `data/` folder.
4. Run the frontend tests. They use only Node's built-in test runner, so there
   is nothing to `npm install`; any current Node.js LTS will do:

   ```
   node --test "tests/frontend/*.test.cjs"
   ```

5. To try the UI, use **test mode**: double-click `run_test.bat`. It serves on
   port `8011`, skips the password and onboarding, keeps all state under
   `data-test/`, and scans media from the git-ignored `test_img/` folder.
   `run_test.bat reset` clears the test database but keeps downloaded model
   weights. Normal mode (`run.bat`) uses port `8010` and `data/`.

## Project conventions

**No frontend build step.** The UI is React (UMD) plus
[htm](https://github.com/developit/htm), served as plain files from `static/`.
Do not introduce a bundler, a transpiler, `package.json` dependencies for the
app itself, or runtime requests to a CDN. Third-party frontend code is
vendored in `static/vendor/` together with its license.

**Cache-busting `?v=`.** `static/index.html` references each stylesheet and
script with a `?v=...` query. When you change a file under `static/`, bump the
version on that file's `<link>`/`<script>` tag. `app.js` and `styles.css` share
one version string and must move together; `tests/test_static_shell.py` checks
this.

**UI strings and i18n.** The original UI text is Traditional Chinese, and the
original text is the translation key. Wrap user-visible strings in `tr()` (in
the frontend, and in the backend via `from .i18n import tr`; use `N_()` for
module-level constants). Use whole sentences with named parameters
(`tr("Showing {n} items", { n })`), never string concatenation. Translations
live in `static/i18n/*.json` (English, Simplified Chinese, Japanese). After
adding or changing strings:

```
python scripts/i18n_sync.py
```

Missing translations are allowed (the original text is shown), but the sync
script's report should not grow without reason, and `tests/test_i18n.py` must
pass. See [docs/I18N.md](docs/I18N.md) for the workflow and the glossary.

**Private data never gets committed.** `data/`, `data-test/`, `test_img/`,
database files and model weights are git-ignored; keep it that way. Do not
commit any real photo or video, thumbnails derived from one, a screenshot that
shows someone's library, or a path that reveals a person's folder structure.
Tests must generate **synthetic** media on the fly (for example with Pillow, as
the existing tests do) instead of shipping image files.

**Model changes.** This project ships no model weights; they are downloaded on
the user's machine when a feature is enabled. Adding or changing a model
requires, in the same pull request:

- a row in [docs/MODEL-LICENSES.md](docs/MODEL-LICENSES.md) with the license,
  whether commercial use is allowed, and the source URL (write "could not
  verify" rather than guessing), following the checklist in its section 4;
- the license facts as a constant in `app/licenses.py`, attached to the model's
  registry entry (`tests/test_model_licenses.py` fails if one is missing);
- if the file does **not** come through `huggingface_hub`: its SHA-256, pinned in
  the source and listed in MODEL-LICENSES.md. Pinned files are collected in
  `downloads.pinned_weights()`, which is what `app/doctor.py` (the system
  diagnostics integrity check) and `scripts/pack-models.py` (the offline model
  pack) read. If your model's path is not derived the way existing ones are,
  extend `pinned_weights()` so both keep covering it;
- an update to the download-size note in the README and the first-run wizard;
- a model whose license is non-commercial or unclear must be **off by default**
  and labeled as such in the UI.

**Network and exposure.** The default bind address stays `127.0.0.1`. LAN access
stays opt-in (toggled in **Settings → General**) and stays behind the password (Argon2id) and
session-cookie gate; every `/api/*` route, including file and thumbnail
serving, must remain behind it. Do not add telemetry, update pings, or any
network request that is not triggered by an explicit user action, and do not
add instructions for exposing the server to the internet.

**Installer invariants.** Many users cannot program, so an install problem is a
bug of the highest priority. A change must never require users to install
Python, CUDA, the CUDA Toolkit, Visual C++ build tools, or any other system
component by hand. Everything lands inside the project folder, with no admin
rights. The one exception is the Microsoft Visual C++ runtime, which PyTorch
needs and a clean Windows lacks: `scripts/setup.ps1` downloads Microsoft's signed
`vc_redist` and installs it itself, behind a single UAC prompt, only when it is
missing. An interrupted install must never leave a half-working environment (the
environment is only marked ready after it verifies). If you touch dependencies
or `scripts/setup.ps1`, test a clean install: delete `.venv/` and `.uv/` and run
`run.bat` again. `scripts/setup.ps1` must stay UTF-8 **with BOM**, and `.bat`
files stay plain ASCII. Package versions come from `requirements.lock`; see
[Updating dependencies](#updating-dependencies).

**Repository layout.** Application code lives in `app/` and `static/`,
Windows setup and maintenance commands in `scripts/` and `installer/`, and
automated tests in `tests/`. The maintainer checkout also contains `legacy/`
for historical design and QA records and `tools/research/` for offline
evaluation. Source comments may refer to those internal paths. Keep local
reports, screenshots and other temporary outputs under `work/`, which Git
ignores.

## Updating dependencies

Python dependencies live in three files:

- `requirements.txt`: what the program needs at run time, as version ranges, with a
  comment wherever a range has a reason. You edit this file.
- `requirements-dev.txt`: the test tools, on their own. You edit this file too.
- `requirements.lock`: the exact version and SHA-256 hashes of every package those two
  files resolve to, for Windows and Python 3.12 (the Python the installer creates).
  It is generated. Never edit it by hand.

The installer installs `requirements.txt` with the lock as a *constraints* file. A
fresh install next month therefore gets the same versions as today, and every
downloaded file is checked against its hash. Constraints only fix versions; the
installer never removes a package because the lock does not list it.

PyTorch is the exception. `torch` and `torchvision` are left out of the lock
because the installer picks the CPU or CUDA build that fits each machine's graphics
driver, and it picks `onnxruntime-gpu` the same way. If the PyTorch a machine ends up
with does not fit the locked versions (an old driver can only get an old PyTorch),
the installer falls back to the ranges in `requirements.txt` and says so in
`logs\install.log`. Environments created with a Python other than 3.12 also install
from the ranges.

After changing `requirements.txt` or `requirements-dev.txt`, regenerate the lock from
the project folder (with `uv` instead of `.uv\uv.exe` if that is the one you use):

```
.uv\uv.exe pip compile requirements.txt requirements-dev.txt --python-version 3.12 --python-platform windows --generate-hashes --no-emit-package torch --no-emit-package torchvision -o requirements.lock
```

- Compile both files together. One lock pins both, so the tests run on exactly the
  versions users get.
- uv keeps the existing pins wherever the new ranges still allow them, and moves only
  what your change requires. To move everything to the newest allowed versions (worth
  doing before a release), add `--upgrade`; to move one package, add
  `--upgrade-package <name>`.
- If you change `$PythonVersion` in `scripts/setup.ps1`, change `--python-version` to
  match.
- Never point `uv sync` or `uv pip sync` at the lock. They uninstall everything it
  does not list, and that includes PyTorch.

Then run `run.bat`: the install record includes the lock's hash, so the installer
notices the change and applies it to `.venv`. Run the tests. For anything beyond a
small bump, also test a clean install: delete `.venv\` and `.uv\`, run `run.bat`,
and check that `.venv\.lis-install-stamp` says `packages=locked`. Commit
`requirements.lock` together with the change that caused it.

Two checks keep the lock honest. `tests/test_requirements_lock.py` fails when the lock
and the requirements files disagree. The weekly install smoke test
(`.github/workflows/install-smoke.yml`) fails when the newest PyTorch no longer fits
the lock. When it does, regenerate the lock with `--upgrade`.

## Building the Windows installer

`installer/` holds the per-user setup program (Inno Setup) and
`OwnLens.exe`, the Start-menu launcher that opens the desktop window.
The installer contains only code. Python, PyTorch and the models are fetched on
the user's machine by `scripts/setup.ps1`, exactly as `run.bat` does it.

```
powershell -ExecutionPolicy Bypass -File installer\build.ps1
```

- You need Inno Setup 6 (`winget install JRSoftware.InnoSetup --scope user`). The
  launcher is compiled with the `csc.exe` that ships with Windows.
- Only committed files are packaged (`git archive`), so commit first. The outputs are
  `installer\build\out\OwnLens-Setup-<version>.exe` and
  `installer\build\out\OwnLens-Portable-<version>.zip`, and the version comes
  from `app/__init__.py`.
- The launcher decides whether the environment is ready the same way
  `scripts/setup.ps1` does (the first line of `.venv\.lis-install-stamp`). If you
  change that stamp, change `EnvReady` in `installer/launcher/Launcher.cs` to match.
- `.github/workflows/installer.yml` builds the installer on every push to `main`, on
  `v*` tags and on pull requests that touch what it packages. It installs a pinned,
  hash-checked Inno Setup (`installer/ci/install-inno.ps1`) and runs
  `installer/ci/smoke-test.ps1`: install, upgrade over itself, uninstall. The
  `Setup.exe`, `Portable.zip` and their SHA-256 files go to a draft GitHub release, because release assets
  don't count against the Actions storage quota. `main` updates one rolling
  `dev-build` draft that keeps only the latest build. A `v*` tag gets its own draft
  to review and publish by hand, and it must match `__version__`. Pull requests get
  a 3-day artifact instead. Builds are not code-signed yet.
- `installer/ci/smoke-test.ps1` really installs and uninstalls for the current user.
  Run it locally only in Windows Sandbox.

## Commit messages

The history uses conventional-commit style: `type(scope): short summary`, with
the scope optional. Common types are `feat`, `fix`, `refactor`, `docs`, `test`
and `chore`. Examples from the log:

```
fix(qa): keep album rename responses on their target
fix(qa): recover failed video frame searches
feat: add adaptive video moment sampling
```

Keep the summary short and in the imperative, and explain the *why* in the body
when it is not obvious. English is preferred; Traditional Chinese also appears in
the existing history. One logical change per commit makes review easier.

## Pull requests

- Branch from `main` and keep the PR focused; unrelated cleanups belong in their
  own PR.
- Fill in the pull request template. In short, before requesting review:
  - `.venv\Scripts\python -m pytest` and `node --test "tests/frontend/*.test.cjs"` pass;
  - no private media, databases, or model weights are included;
  - `?v=` is bumped for every changed file under `static/`;
  - `python scripts/i18n_sync.py` has been run if UI strings changed;
  - `requirements.lock` has been regenerated if `requirements*.txt` changed;
  - MODEL-LICENSES.md, `app/licenses.py` and the pinned-hash lists are updated if
    a model was added;
  - a bug fix comes with a test that fails without the fix, where practical.
- UI changes: describe what changed and include a screenshot made from
  **synthetic or placeholder media** in test mode, never from your own library.
- Expect questions and requests for changes. Review is done by one person in
  spare time, so please be patient; a PR that has had no activity for a long
  time may be closed, and can always be reopened.

## License of contributions

This project is licensed under the [Apache License 2.0](LICENSE). By submitting
a contribution you agree that it is licensed under the same terms (inbound =
outbound), as described in section 5 of the license. Only submit work you have
the right to contribute; do not copy code from projects whose licenses are
incompatible with Apache-2.0, and keep third-party notices intact (see
[NOTICE](NOTICE)).
