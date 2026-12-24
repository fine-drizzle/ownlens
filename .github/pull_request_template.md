## What and why

<!-- What does this change, and why is it needed? Keep it to one logical change. -->

## Linked issue

<!-- e.g. "Closes #123". Non-trivial changes should have an issue first; see CONTRIBUTING.md. -->

## How it was tested

<!-- Commands you ran, and what you checked by hand (test mode: run_test.bat). -->

## Checklist

- [ ] `.venv\Scripts\python -m pytest` passes
- [ ] `node --test "tests/frontend/*.test.cjs"` passes
- [ ] No private data is included: no real photos or videos, no `data/`, `data-test/` or `test_img/` content, no database files, no model weights. Any new tests generate synthetic media.
- [ ] If anything under `static/` changed: the `?v=` version is bumped in `static/index.html` (`app.js` and `styles.css` move together)
- [ ] If UI strings changed: wrapped in `tr()` and `python scripts/i18n_sync.py` has been run
- [ ] If a model was added or changed: `docs/MODEL-LICENSES.md`, `app/licenses.py` and the pinned SHA-256 list are updated, and a non-commercial or unclear license defaults to off
- [ ] If installation or dependencies changed: `requirements.lock` is regenerated (see CONTRIBUTING.md, "Updating dependencies"), and a clean install (delete `.venv/` and `.uv/`, then run `run.bat`) works without asking the user to install anything by hand
- [ ] The default bind address is still `127.0.0.1`, and anything LAN-related stays opt-in and behind the password
- [ ] Screenshots, if any, use placeholder or synthetic media only

By submitting this pull request I agree that my contribution is licensed under the Apache License 2.0.
