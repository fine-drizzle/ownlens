"""Shell HTML must never be cached by the browser.

`?v=...` in index.html is the sole frontend cache-busting switch: after editing
app.js or styles.css, only the version query changes. If the shell itself is
cached, upgraded clients keep receiving the old index.html pointing at stale
assets, looking as though updates had no effect (an issue hit in both local dev
and upgrade paths).
"""
import re

from fastapi.testclient import TestClient

import app.main as main


def test_index_html_is_always_revalidated(app_db):
    response = TestClient(main.app).get("/")

    assert response.status_code == 200
    assert "no-cache" in response.headers.get("cache-control", "")


def test_versioned_assets_stay_cacheable(app_db):
    response = TestClient(main.app).get("/app.js")

    assert response.status_code == 200
    assert "no-cache" not in response.headers.get("cache-control", "")


def test_shell_references_versioned_assets(app_db):
    body = TestClient(main.app).get("/").text

    versions = set(re.findall(r'(?:styles\.css|app\.js)\?v=([^"\']+)', body))
    assert len(versions) == 1, f"app.js 與 styles.css 的版號要一起動:{versions}"
