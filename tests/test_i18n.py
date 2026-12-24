"""介面語言:協商、翻譯、外殼注入與字典本身的一致性(app/i18n.py、static/i18n.js)。"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app import i18n

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _reset_last_seen(monkeypatch):
    # 中介層會記住最近一次請求的語言給背景工作用;別讓它漏到其他測試。
    monkeypatch.setattr(i18n, "_last_seen", i18n.SOURCE_LANG)


@pytest.fixture
def fake_catalogs(tmp_path, monkeypatch):
    (tmp_path / "en.json").write_text(json.dumps({
        "相簿": "Album",
        "已選 {n}": "{n} selected",
        "{n} 張照片": {"one": "{n} photo", "other": "{n} photos"},
        "還沒翻": None,
    }, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(i18n, "CATALOG_DIR", tmp_path)
    i18n._cache.clear()
    yield tmp_path
    i18n._cache.clear()


@pytest.mark.parametrize("cookie, accept, want", [
    ("en", "zh-TW", "en"),                    # cookie 優先
    ("zh-Hans", None, "zh-Hans"),
    ("klingon", "ja-JP,ja;q=0.9", "ja"),      # 壞 cookie 當沒有
    (None, "zh-TW,zh;q=0.9,en;q=0.8", "zh-Hant"),
    (None, "zh-CN,zh;q=0.9", "zh-Hans"),
    (None, "zh", "zh-Hant"),
    (None, "fr-FR,fr;q=0.9,en;q=0.5", "en"),  # 依 q 排序找第一個支援的
    (None, "fr-FR,de;q=0.9", "en"),           # 都不支援:英文比繁中可能看得懂
    (None, "ja;q=0.2,en;q=0.9", "en"),
    (None, None, "zh-Hant"),                  # 什麼都沒說:原文
    (None, "*", "zh-Hant"),
])
def test_negotiate(cookie, accept, want):
    assert i18n.negotiate(cookie, accept) == want


def test_tr_translates_formats_and_falls_back(fake_catalogs):
    token = i18n.set_lang("en")
    try:
        assert i18n.tr("相簿") == "Album"
        assert i18n.tr("已選 {n}", n=3) == "3 selected"
        assert i18n.tr("{n} 張照片", n=1) == "1 photo"
        assert i18n.tr("{n} 張照片", n="1,234") == "1,234 photos"
        assert i18n.tr("還沒翻") == "還沒翻"
        assert i18n.tr("沒有這條 {x}", x="!") == "沒有這條 !"
        assert i18n.tr("不是參數 {x} {y}", x=1) == "不是參數 1 {y}"
    finally:
        i18n.reset_lang(token)
    assert i18n.tr("相簿") == "相簿"


def test_shell_page_follows_cookie_and_accept_language(api_client, fake_catalogs):
    (fake_catalogs / "en.json").write_text(json.dumps({"私人媒體庫": "Private Library"}), encoding="utf-8")
    i18n._cache.clear()
    page = api_client.get("/", headers={"Accept-Language": "en-US"}).text
    assert '<html lang="en">' in page
    assert "<title>OwnLens · Private Library</title>" in page
    assert '<script src="/i18n/en.js?v=' in page

    api_client.cookies.set("lis_lang", "zh-Hant")
    page = api_client.get("/index.html", headers={"Accept-Language": "en-US"}).text
    assert '<html lang="zh-Hant">' in page and "私人媒體庫" in page


def test_catalog_script(api_client, fake_catalogs):
    r = api_client.get("/i18n/en.js")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/javascript")
    body = r.text
    assert 'window.LIS_LANG="en"' in body
    assert '"相簿":"Album"' in body and "還沒翻" not in body  # 未翻的條目不送
    assert api_client.get("/i18n/xx.js").status_code == 404


def test_api_errors_use_request_language(api_client, fake_catalogs):
    (fake_catalogs / "en.json").write_text(
        json.dumps({"相簿名稱不能為空": "Album name can't be empty"}), encoding="utf-8")
    i18n._cache.clear()
    cid = api_client.post("/api/collections", json={"name": "旅行"}).json()["id"]
    api_client.cookies.set("lis_lang", "en")
    r = api_client.patch(f"/api/collections/{cid}/rename", json={"name": "  "})
    assert r.status_code == 400
    assert r.json()["detail"] == "Album name can't be empty"
    # 背景工作沒有請求可看,沿用最近一次 API 請求的語言。
    assert i18n.current_lang() == "en"


def test_shipped_catalogs_are_consistent():
    """字典裡的 {參數} 要和原文一致(--check 也看缺漏,但缺漏不擋測試)。"""
    sys.path.insert(0, str(ROOT / "scripts"))
    import i18n_sync

    keys = i18n_sync.extract()
    for lang in i18n_sync.TARGETS:
        cat = i18n_sync.load(lang)
        assert not i18n_sync.problems(lang, cat, keys)
        assert all(not k.startswith("@") for k in cat)


def test_sync_script_runs():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "i18n_sync.py"), "--todo", "en"],
                       capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stderr
    json.loads(r.stdout)
