"""外殼 HTML 不能被瀏覽器快取住。

index.html 裡的 `?v=…` 是唯一的前端更新開關:改了 app.js/styles.css 之後
只有版號會變。外殼本身若被快取,升級的人拿到的還是舊 index.html 指到的舊
資產,看起來就像「改了沒生效」—— 這在本機開發與升級路徑上都咬過一次。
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
