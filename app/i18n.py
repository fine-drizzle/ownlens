"""介面語言:語言協商、翻譯字串、把字典送到前端。

原文(繁體中文)本身就是 key —— gettext 的作法。程式碼照樣讀得懂,沒翻到的
字串退回原文,不會壞掉。字典放在 ``static/i18n/<lang>.json``,前後端共用同一份;
``scripts/i18n_sync.py`` 會把程式裡 ``t("…")`` / ``tr("…")`` / ``N_("…")`` 的原文
同步進每一份字典,並列出還沒翻的。

字典的值可以是字串,或是依 ``n`` 參數選複數形的物件
(``{"one": "{n} photo", "other": "{n} photos"}``,鍵是 CLDR 複數類別)。
參數一律寫成 ``{name}``;字串裡其他的大括號原樣保留。

語言從哪裡來:
  1. ``lis_lang`` cookie(設定 › 一般 › 介面語言 寫的);
  2. 沒有 cookie 就看瀏覽器的 Accept-Language;
  3. 都沒有就是原文。
背景工作不在任何請求裡,用的是最近一次請求的語言(單人使用的本機 App,
這就是「使用者現在看的語言」)。
"""

from __future__ import annotations

import contextvars
import json
import re
import threading
from http.cookies import SimpleCookie
from pathlib import Path

SOURCE_LANG = "zh-Hant"
# (code, 原生名稱)。順序就是設定頁下拉選單的順序。
LANGUAGES: tuple[tuple[str, str], ...] = (
    ("zh-Hant", "繁體中文"),
    ("zh-Hans", "简体中文"),
    ("en", "English"),
    ("ja", "日本語"),
)
SUPPORTED = frozenset(code for code, _ in LANGUAGES)
COOKIE_NAME = "lis_lang"

CATALOG_DIR = Path(__file__).resolve().parent.parent / "static" / "i18n"

_current: contextvars.ContextVar[str | None] = contextvars.ContextVar("lis_lang", default=None)
_last_seen = SOURCE_LANG

_PARAM = re.compile(r"\{(\w+)\}")
_cache: dict[str, tuple[float, dict]] = {}
_cache_lock = threading.Lock()


# ---------- 語言協商 ----------

def normalize(tag: str | None) -> str | None:
    """把 BCP-47 標籤對到支援的語言;對不到回 None。"""
    if not tag:
        return None
    t = tag.strip().replace("_", "-").lower()
    if not t or t == "*":
        return None
    if t in ("zh-hant", "zh-tw", "zh-hk", "zh-mo") or t.startswith("zh-hant-"):
        return "zh-Hant"
    if t in ("zh-hans", "zh-cn", "zh-sg", "zh-my") or t.startswith("zh-hans-"):
        return "zh-Hans"
    if t == "zh":
        return "zh-Hant"
    primary = t.split("-", 1)[0]
    if primary == "en":
        return "en"
    if primary == "ja":
        return "ja"
    return None


def negotiate(cookie_value: str | None, accept_language: str | None) -> str:
    chosen = normalize(cookie_value)
    if chosen:
        return chosen
    if accept_language:
        ranked = []
        for i, part in enumerate(accept_language.split(",")):
            bits = part.strip().split(";")
            q = 1.0
            for b in bits[1:]:
                b = b.strip()
                if b.startswith("q="):
                    try:
                        q = float(b[2:])
                    except ValueError:
                        q = 0.0
            ranked.append((-q, i, bits[0]))
        ranked.sort()
        for neg_q, _, tag in ranked:
            if neg_q >= 0:
                break
            lang = normalize(tag)
            if lang:
                return lang
        # 瀏覽器有表態、但沒有一個是我們支援的:英文比繁中更可能看得懂。
        if any(-q > 0 and tag.strip() not in ("", "*") for q, _, tag in ranked):
            return "en"
    return SOURCE_LANG


def current_lang() -> str:
    return _current.get() or _last_seen


def set_lang(lang: str):
    """在目前的 context 裡指定語言;回傳 token 給 ``reset_lang``。測試與背景工作用。"""
    return _current.set(lang if lang in SUPPORTED else SOURCE_LANG)


def reset_lang(token) -> None:
    _current.reset(token)


def remember(lang: str) -> None:
    global _last_seen
    if lang in SUPPORTED:
        _last_seen = lang


# ---------- 字典 ----------

def catalog_path(lang: str) -> Path:
    return CATALOG_DIR / f"{lang}.json"


def catalog(lang: str) -> dict:
    """讀字典(依檔案 mtime 快取;改了字典不必重開伺服器)。原文語言是空字典。"""
    if lang == SOURCE_LANG or lang not in SUPPORTED:
        return {}
    path = catalog_path(lang)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return {}
    with _cache_lock:
        hit = _cache.get(lang)
        if hit and hit[0] == mtime:
            return hit[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    data = {k: v for k, v in data.items() if v not in (None, "") and not k.startswith("@")}
    with _cache_lock:
        _cache[lang] = (mtime, data)
    return data


def catalog_version(lang: str) -> str:
    try:
        return str(int(catalog_path(lang).stat().st_mtime))
    except OSError:
        return "0"


# ---------- 翻譯 ----------

_PLURAL_ONE = {"en"}  # 其餘支援的語言(中、日)沒有單複數之分,只用 other。


def _plural_category(lang: str, n) -> str:
    try:
        value = float(str(n).replace(",", ""))
    except (TypeError, ValueError):
        return "other"
    if lang in _PLURAL_ONE and value == 1:
        return "one"
    return "other"


def format_params(text: str, params: dict) -> str:
    if not params:
        return text
    return _PARAM.sub(lambda m: str(params[m.group(1)]) if m.group(1) in params else m.group(0), text)


def tr(source: str, /, **params) -> str:
    """翻成目前的語言再代入 ``{name}`` 參數。"""
    lang = current_lang()
    text = catalog(lang).get(source, source) if lang != SOURCE_LANG else source
    if isinstance(text, dict):
        text = text.get(_plural_category(lang, params.get("n"))) or text.get("other") or source
    return format_params(text, params)


def N_(source: str) -> str:
    """只是標記:模組層級的常數在 import 時還不知道語言,送出前再 ``tr()``。"""
    return source


# ---------- ASGI ----------

def _cookie(headers: list[tuple[bytes, bytes]]) -> str | None:
    for key, value in headers:
        if key == b"cookie":
            jar = SimpleCookie()
            try:
                jar.load(value.decode("latin-1"))
            except Exception:  # 壞掉的 cookie 不該讓整個請求失敗
                continue
            if COOKIE_NAME in jar:
                return jar[COOKIE_NAME].value
    return None


def _header(headers: list[tuple[bytes, bytes]], name: bytes) -> str | None:
    for key, value in headers:
        if key == name:
            return value.decode("latin-1")
    return None


def request_lang(scope) -> str:
    headers = scope.get("headers") or []
    return negotiate(_cookie(headers), _header(headers, b"accept-language"))


class LanguageMiddleware:
    """每個 HTTP 請求協商一次語言,放進 contextvar 給 ``tr()`` 用。"""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        lang = request_lang(scope)
        if scope.get("path", "").startswith("/api/"):
            remember(lang)
        token = _current.set(lang)
        try:
            await self.app(scope, receive, send)
        finally:
            _current.reset(token)


def catalog_script(lang: str) -> str:
    """給前端的字典,寫成同步載入的 script。"""
    data = catalog(lang)
    languages = [{"code": code, "name": name} for code, name in LANGUAGES]
    return (
        f"window.LIS_LANG={json.dumps(lang)};"
        f"window.LIS_LANGUAGES={json.dumps(languages, ensure_ascii=False)};"
        f"window.LIS_MESSAGES={json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n"
    )


# index.html 裡的原文(<title>、meta)。
SHELL_STRINGS = (
    N_("以文字、標籤、人物與姿態搜尋本機照片與影片。所有處理都在這台電腦完成，不上傳任何檔案。"),
    N_("私人媒體庫"),
)


def localize_shell(html: str, lang: str) -> str:
    """把 index.html 換成這個語言:``<html lang>``、title/meta 與字典的 script。"""
    from html import escape

    html = html.replace('<html lang="zh-Hant">', f'<html lang="{lang}">', 1)
    messages = catalog(lang)
    for source in SHELL_STRINGS:
        text = messages.get(source)
        if isinstance(text, str):
            html = html.replace(source, escape(text, quote=True))
    tag = f'<script src="/i18n/{lang}.js?v={catalog_version(lang)}"></script>'
    return html.replace("<!-- i18n-catalog -->", tag, 1)
