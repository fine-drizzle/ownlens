# OwnLens architecture

## Startup and process boundaries

| Entry point | Execution path |
| --- | --- |
| `run.bat` | `scripts/setup.ps1` prepares Python and dependencies, then starts Uvicorn with `app.main:app`. The browser opens once the loopback server is ready. |
| `run.bat desktop` or packaged `OwnLens.exe` | `app/desktop_window.py` hosts the UI in Edge WebView2 and supervises the `app/desktop_server.py` Uvicorn child. The desktop window uses the same UI and API as the browser. |
| `run_test.bat` | Runs the browser entry with `LIS_TEST_MODE=1`, `data-test/` and `test_img/`. This mode skips the password and onboarding and disables LAN access. |

The server binds to loopback by default, starting at port 8010 in normal
mode and 8011 in test mode. Normal mode supports opt-in phone access on the
local network. API authentication runs through `app/auth.py`.
See [Security](../SECURITY.md) and
[Troubleshooting](TROUBLESHOOTING.md#phone-access-on-the-local-network).

`app/main.py` owns the server lifespan. It takes a library writer lock
before opening the database, bootstraps job handlers and starts background
services. Shutdown stops the job scheduler and waits for
workers and model services before releasing the writer lock.

## Data and background work

- `app/db.py` owns the live SQLite paths and migrations. The default
  library is `data/library.sqlite3` relative to the application directory.
  Set `LIS_DATA_DIR` before startup to select another library. Thumbnails,
  model weights, transcodes, saved moment images and the trash live under
  the library directory. Before an existing database is upgraded, the
  migration code writes a database backup under `backups/`.
- `app/jobs.py` registers feature handlers and assigns them to lanes such
  as library indexing, video, and recognition. The persistent runner lives
  in `app/infrastructure/jobs/` and defaults to up to three worker threads.
  `LIS_JOB_WORKERS` overrides the worker limit.
- `app/indexer.py` registers scanned media and builds image indexes.
  `app/video.py` handles video probing, frame sampling, indexing and
  playback preparation. `app/infrastructure/resources/artifact_leases.py`
  coordinates video artifacts, and `app/video_bookmarks.py` and `app/moment_sync.py`
  handle saved moments.
- `app/models.py` provides semantic embeddings.
  `app/visual_model.py` manages the separate DINOv2 similarity model.
  `app/search.py` builds results and ranking, and `app/composition.py`
  handles multiple references and visual axes. `app/labels.py` records
  labels and `app/classifiers.py` trains and scores them. See
  [Pose similarity](POSE-SIMILARITY.md) and [Model licenses](MODEL-LICENSES.md).

## Browser UI

`static/index.html` loads vendored React and htm, shared styles, and
the page scripts. `static/app.js` mounts the application and provides
shared navigation, search and viewers. The `static/v2-*.js` scripts are
part of the production UI and include library, Explore, Organize, Settings
and player components. The frontend has no build step. It calls the same
server's `/api/` routes and shares its translation catalogs with Python.
See [Internationalization](I18N.md) and [Contributing](../CONTRIBUTING.md).
