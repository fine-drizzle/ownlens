"""Interface language: language negotiation, string translation, and shipping the catalog to the frontend.

The source text (Traditional Chinese) serves directly as the gettext key so code
stays readable and untranslated strings safely fall back to the source text.
Catalogs live in ``static/i18n/<lang>.json`` and are shared by backend and
frontend; ``scripts/i18n_sync.py`` syncs ``t("…")`` / ``tr("…")`` / ``N_("…")``
keys into each catalog and reports untranslated entries.

Catalog values may be plain strings or CLDR plural maps selected by ``n``
(``{"one": "{n} photo", "other": "{n} photos"}``).
Parameters always use ``{name}``; any other braces in the string are left intact.

Language resolution order:
  1. ``lis_lang`` cookie (written by Settings > General > Interface Language);
  2. Browser ``Accept-Language`` header if no cookie is set;
  3. Otherwise fall back to the source language.
Background jobs run outside any HTTP request and reuse the most recently seen
request language (for a single-user local app, the language the user is viewing).
"""

from __future__ import annotations

import contextvars
import json
import re
import threading
from http.cookies import SimpleCookie
from pathlib import Path

SOURCE_LANG = "zh-Hant"
# (code, native name). Order matches the Settings dropdown menu.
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


# ---------- Language negotiation ----------

def normalize(tag: str | None) -> str | None:
    """Map a BCP-47 tag to a supported language, or None if unsupported."""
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
        # The browser expressed preferences, none of which we support: English is the safest fallback.
        if any(-q > 0 and tag.strip() not in ("", "*") for q, _, tag in ranked):
            return "en"
    return SOURCE_LANG


def current_lang() -> str:
    return _current.get() or _last_seen


def set_lang(lang: str):
    """Set the language in the current context; returns a token for ``reset_lang``. Used by tests and background jobs."""
    return _current.set(lang if lang in SUPPORTED else SOURCE_LANG)


def reset_lang(token) -> None:
    _current.reset(token)


def remember(lang: str) -> None:
    global _last_seen
    if lang in SUPPORTED:
        _last_seen = lang


# ---------- Catalogs ----------

def catalog_path(lang: str) -> Path:
    return CATALOG_DIR / f"{lang}.json"


def catalog(lang: str) -> dict:
    """Load the catalog (cached by file mtime so edits take effect without restarting). Empty dict for source language."""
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


# ---------- Translation ----------

_PLURAL_ONE = {"en"}  # Other supported languages (Chinese, Japanese) do not inflect singular/plural; always use "other".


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
    """Translate into the current language and substitute ``{name}`` parameters."""
    lang = current_lang()
    text = catalog(lang).get(source, source) if lang != SOURCE_LANG else source
    if isinstance(text, dict):
        text = text.get(_plural_category(lang, params.get("n"))) or text.get("other") or source
    return format_params(text, params)


def N_(source: str) -> str:
    """Marker only: module-level constants do not know the language at import time; call ``tr()`` before sending."""
    return source


# ---------- ASGI ----------

def _cookie(headers: list[tuple[bytes, bytes]]) -> str | None:
    for key, value in headers:
        if key == b"cookie":
            jar = SimpleCookie()
            try:
                jar.load(value.decode("latin-1"))
            except Exception:  # A malformed cookie must not fail the whole request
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
    """Negotiate the language once per HTTP request and store it in a contextvar for ``tr()``."""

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
    """Emit the frontend catalog as a synchronously loaded script."""
    data = catalog(lang)
    languages = [{"code": code, "name": name} for code, name in LANGUAGES]
    return (
        f"window.LIS_LANG={json.dumps(lang)};"
        f"window.LIS_LANGUAGES={json.dumps(languages, ensure_ascii=False)};"
        f"window.LIS_MESSAGES={json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n"
    )


# Source strings inside index.html (<title>, meta).
SHELL_STRINGS = (
    N_("以文字、標籤、人物與姿態搜尋本機照片與影片。所有處理都在這台電腦完成，不上傳任何檔案。"),
    N_("私人媒體庫"),
)


def localize_shell(html: str, lang: str) -> str:
    """Localize index.html for the given language: ``<html lang>``, title/meta, and catalog script."""
    from html import escape

    html = html.replace('<html lang="zh-Hant">', f'<html lang="{lang}">', 1)
    messages = catalog(lang)
    for source in SHELL_STRINGS:
        text = messages.get(source)
        if isinstance(text, str):
            html = html.replace(source, escape(text, quote=True))
    tag = f'<script src="/i18n/{lang}.js?v={catalog_version(lang)}"></script>'
    return html.replace("<!-- i18n-catalog -->", tag, 1)
