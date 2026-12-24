"""HTML shell localization and i18n catalog script routes."""

from pathlib import Path

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse

from .. import i18n

router = APIRouter()

STATIC_DIR = Path(__file__).resolve().parent.parent.parent / "static"

_SHELL_HEADERS = {
    "Cache-Control": "no-cache, must-revalidate",
    "Vary": "Cookie, Accept-Language",
}


@router.get("/", include_in_schema=False)
@router.get("/index.html", include_in_schema=False)
def shell_page():
    """Localize index.html to the active request language."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(
        i18n.localize_shell(html, i18n.current_lang()), headers=_SHELL_HEADERS
    )


@router.get("/manifest.webmanifest", include_in_schema=False)
def web_manifest():
    return FileResponse(
        STATIC_DIR / "manifest.webmanifest",
        media_type="application/manifest+json",
        headers={"Cache-Control": "no-cache"},
    )


@router.get("/i18n/{lang}.js", include_in_schema=False)
def i18n_catalog_script(lang: str, v: str | None = None):
    if lang not in i18n.SUPPORTED:
        raise HTTPException(404)
    cache = (
        "public, max-age=31536000, immutable"
        if v == i18n.catalog_version(lang)
        else "no-cache"
    )
    return Response(
        i18n.catalog_script(lang),
        media_type="text/javascript; charset=utf-8",
        headers={"Cache-Control": cache},
    )
