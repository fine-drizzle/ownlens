"""Model-download resilience: retries, resume, mirrors, and — above all —
failure messages a non-programmer can act on.

The first run downloads 0.6–1.7GB of model weights, so this is where a new
user is most likely to get stuck, and "download failed" plus a Python traceback is
worthless to them. Every failure here resolves to one of a handful of causes
they can actually do something about: no network, blocked by a firewall/proxy,
too slow, disk full, no write permission. Anything we cannot classify keeps its
original message rather than being flattened into a vague one.

Two things are deliberately *not* here:
  * No automatic mirror switching. The mirror is an explicit setting; silently
    routing a user's downloads through a third-party host would break the
    promise that this app only talks to hosts the user chose.
  * No network call at import time. `apply()` only sets environment variables.
"""
from __future__ import annotations

import errno
import hashlib
import os
import shutil
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from . import db
from .i18n import N_, tr

ENDPOINT_KEY = "hf_endpoint"
DEFAULT_ENDPOINT = "https://huggingface.co"
# List only options users are likely to need; mirrors are always opt-in, never auto-switched.
MIRRORS = [
    {"url": DEFAULT_ENDPOINT, "label": N_("官方 huggingface.co"), "note": N_("預設。大多數地區直接可用。")},
    {"url": "https://hf-mirror.com", "label": "hf-mirror.com",
     "note": N_("社群鏡像,中國大陸等連不上官方站時可用;非官方站,請自行評估信任。")},
]


def mirrors() -> list[dict]:
    """MIRRORS translated into the active language (constants hold source strings)."""
    return [{**m, "label": tr(m["label"]), "note": tr(m["note"])} for m in MIRRORS]


USER_AGENT = "OwnLens/1.0"
CHUNK = 1024 * 1024
DEFAULT_TIMEOUT = 60
DEFAULT_RETRIES = 4


class DownloadError(RuntimeError):
    """A download failure that already carries a user-actionable message."""

    def __init__(self, message: str, code: str = "unknown", hint: str | None = None):
        super().__init__(message if not hint else f"{message}{hint}")
        self.code = code
        self.plain_message = message
        self.hint = hint


# ---------- Mirror configuration ----------

def endpoint() -> str:
    return db.get_setting(ENDPOINT_KEY, DEFAULT_ENDPOINT) or DEFAULT_ENDPOINT


def validate_endpoint(url: str | None) -> str:
    value = (url or "").strip().rstrip("/") or DEFAULT_ENDPOINT
    if not value.startswith(("http://", "https://")):
        raise ValueError(tr("鏡像網址必須以 http:// 或 https:// 開頭"))
    if any(ch.isspace() for ch in value):
        raise ValueError(tr("鏡像網址不可包含空白"))
    parsed = urllib.parse.urlparse(value)
    if not parsed.hostname:
        raise ValueError(tr("鏡像網址格式不正確"))
    return value


def set_endpoint(url: str | None) -> str:
    value = validate_endpoint(url)
    db.set_setting(ENDPOINT_KEY, value)
    apply()
    return value


def apply() -> str:
    """Publish the chosen endpoint to huggingface_hub.

    HF_ENDPOINT is read into ``huggingface_hub.constants.ENDPOINT`` at *import*
    time, so setting the environment variable alone is not enough once anything
    has already imported the hub — patch the loaded module too, and every later
    URL build picks it up.
    """
    value = endpoint()
    os.environ["HF_ENDPOINT"] = value
    # On slow links, the default 10s etag/connect timeout fails before downloads even start.
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    hub = sys.modules.get("huggingface_hub.constants")
    if hub is not None:
        setattr(hub, "ENDPOINT", value)
        for name in ("HUGGINGFACE_CO_URL_TEMPLATE",):
            template = getattr(hub, name, None)
            if isinstance(template, str) and "{repo_id}" in template:
                head, sep, tail = template.partition("/{repo_id}")
                if sep:
                    setattr(hub, name, value + sep + tail)
    return value


# ---------- Failure classification ----------

_MESSAGES = {
    "offline": (N_("連不上網路,無法下載模型。"),
                N_("請確認這台電腦可以上網;若是公司或學校網路,可能需要設定代理,"
                   "或改用鏡像站(設定 → 模型下載)。")),
    "blocked": (N_("下載被拒絕或攔截,通常是防火牆、公司代理或憑證檢查造成的。"),
                N_("可在「設定 → 模型下載」改用鏡像站,或換一個網路重試。")),
    "timeout": (N_("下載逾時。"),
                N_("多半是網路太慢或不穩;直接重試即可,已下載的部分會續傳。")),
    "interrupted": (N_("下載中途斷線。"), N_("重試會從中斷的地方續傳,不必重頭下載。")),
    "disk_full": (N_("磁碟空間不足,無法完成下載。"),
                  N_("請清出空間後重試(單一模型權重約需 0.6–1.7GB)。")),
    "permission": (N_("沒有寫入權限,無法儲存模型檔案。"),
                   N_("請確認防毒軟體或資料夾權限允許寫入 data\\models。")),
    "not_found": (N_("下載來源上找不到這個檔案(404)。"),
                  N_("若正在使用鏡像站,可能是該站沒有這個模型;改回官方站再試一次。")),
    "server_error": (N_("下載伺服器暫時無法服務。"), N_("請稍後再重試。")),
    "corrupt": (N_("下載回來的模型檔內容與預期不符,已經丟棄不會使用。"),
                N_("多半是下載中途損毀,重試一次通常就好。"
                   "若換成鏡像站之後才開始出現,請改回官方站(設定 → 模型下載)——"
                   "這代表那個站給的檔案和官方的不一樣。")),
}


def _messages(code: str) -> tuple[str, str]:
    """(message, hint) translated into the active language (_MESSAGES holds source strings because language is unknown at import time)."""
    message, hint = _MESSAGES[code]
    return tr(message), tr(hint)

# Exception class names / message fragments -> code. Avoid importing requests or
# huggingface_hub directly (they may not be loaded and should not become hard dependencies).
_NAME_CODES = [
    ("LocalEntryNotFoundError", "offline"),
    ("ConnectTimeout", "timeout"),
    ("ReadTimeout", "timeout"),
    ("ProxyError", "blocked"),
    ("SSLError", "blocked"),
    ("ChunkedEncodingError", "interrupted"),
    ("IncompleteRead", "interrupted"),
    ("ConnectionError", "offline"),
]
_TEXT_CODES = [
    ("getaddrinfo failed", "offline"),
    ("failed to resolve", "offline"),
    ("name or service not known", "offline"),
    ("temporary failure in name resolution", "offline"),
    ("max retries exceeded", "offline"),
    ("we couldn't connect", "offline"),
    ("proxy", "blocked"),
    ("certificate", "blocked"),
    ("ssl", "blocked"),
    ("timed out", "timeout"),
    ("connection reset", "interrupted"),
    ("connection aborted", "interrupted"),
    ("no space left", "disk_full"),
    ("there is not enough space", "disk_full"),
    ("access is denied", "permission"),
    ("permission denied", "permission"),
]


def _chain(exc: BaseException):
    seen = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def classify(exc: BaseException) -> str:
    """Map any exception to one of the _MESSAGES codes, or "unknown"."""
    for item in _chain(exc):
        if isinstance(item, DownloadError):
            return item.code
        if isinstance(item, urllib.error.HTTPError):
            if item.code == 404:
                return "not_found"
            if item.code in (401, 403, 407, 451):
                return "blocked"
            if item.code >= 500 or item.code == 429:
                return "server_error"
        if isinstance(item, ssl.SSLError):
            return "blocked"
        if isinstance(item, socket.gaierror):
            return "offline"
        if isinstance(item, (socket.timeout, TimeoutError)):
            return "timeout"
        if isinstance(item, (ConnectionResetError, ConnectionAbortedError)):
            return "interrupted"
        if isinstance(item, PermissionError):
            return "permission"
        if isinstance(item, OSError) and item.errno == errno.ENOSPC:
            return "disk_full"
        if isinstance(item, OSError) and item.errno == errno.EACCES:
            return "permission"
        if isinstance(item, (ConnectionError, urllib.error.URLError)):
            # URLError's underlying cause lives on .reason (a string or another exception).
            reason = getattr(item, "reason", None)
            if isinstance(reason, BaseException) and reason is not item:
                nested = classify(reason)
                if nested != "unknown":
                    return nested
            return "offline"

        name = type(item).__name__
        for needle, code in _NAME_CODES:
            if needle in name:
                return code
        text = str(item).lower()
        for needle, code in _TEXT_CODES:
            if needle in text:
                return code
    return "unknown"


def explain(exc: BaseException) -> str:
    """One line, in the user's language, saying what went wrong and what to do.

    Unknown failures keep their original message: a wrong-but-friendly message
    is worse than a technical-but-true one.
    """
    code = classify(exc)
    if code == "unknown":
        return str(exc) or type(exc).__name__
    message, hint = _messages(code)
    return f"{message}{hint}"


# ---------- Disk space ----------

def dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            continue
    return total


def free_bytes(path: Path | None = None) -> int:
    target = path or db.MODELS_DIR
    while not target.exists() and target.parent != target:
        target = target.parent
    return shutil.disk_usage(target).free


def ensure_space(needed_bytes: int, path: Path | None = None) -> None:
    """Fail before downloading rather than half-way through.

    Asks for 1.5x the payload: archives get extracted, and a disk that fills up
    mid-write leaves a half-written model that looks like corruption.
    """
    if needed_bytes <= 0:
        return
    required = int(needed_bytes * 1.5)
    available = free_bytes(path)
    if available < required:
        raise DownloadError(
            tr("磁碟空間不足:還需要約 {need}GB,目前只剩 {have}GB。",
               need=f"{required / (1024 ** 3):.1f}", have=f"{available / (1024 ** 3):.1f}"),
            code="disk_full", hint=tr("請清出空間後再試一次。"))


# ---------- Integrity ----------

def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks so a 300MB archive costs no memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_installed(path: Path, expected: str, what: str | None = None) -> None:
    """Verify a weight file that is *already* on disk, before it is loaded.

    Downloading is not the only way a model gets here: `scripts/pack-models.py`
    produces an offline pack that users copy between machines by hand, and that
    path never passes through `fetch()`. Checking at load time covers both, and
    costs ~200ms once per process against an ONNX graph that takes seconds to
    initialise anyway.

    A mismatch is reported rather than silently repaired: the file may have been
    placed there deliberately, and deleting a few hundred MB on the user's
    behalf is not ours to decide. The message names the path so the fix is one
    obvious step.
    """
    what = what or tr("模型檔")
    try:
        verify_sha256(path, expected, what)
    except DownloadError as exc:
        raise DownloadError(
            tr("{what} 與預期的內容不符,已停止載入。", what=what),
            code="corrupt",
            hint=tr("請刪除 {path} 後重新啟動,程式會重新下載。"
                    "若這個檔案來自離線模型包,請向來源確認那個包的完整性。", path=path),
        ) from exc


def verify_sha256(path: Path, expected: str, what: str | None = None) -> None:
    """Raise DownloadError(code="corrupt") unless `path` hashes to `expected`.

    Every weight this app downloads outside huggingface_hub goes through here
    before anything opens it — the ONNX graphs in particular are handed
    straight to onnxruntime, which executes whatever it is given. The download
    endpoint is user-switchable (settings → Model Downloads), so "it came over TLS"
    only proves the bytes arrived intact from *whichever* host was configured,
    not that they are the weights upstream published.

    `expected` is compared case-insensitively; an empty/None pin means the
    caller has nothing to check against and is a programming error, not a
    silently-skipped check.
    """
    what = what or tr("模型檔")
    if not expected:
        raise ValueError(tr("{what} 沒有可比對的 SHA-256(pin 遺失)", what=what))
    actual = sha256_file(path)
    if actual.lower() != expected.lower():
        message, hint = _messages("corrupt")
        raise DownloadError(tr("{message}({what}:預期 {expected}…,實際 {actual}…)",
                               message=message, what=what, expected=expected[:12],
                               actual=actual[:12]), code="corrupt", hint=hint)


def pinned_weights() -> list[dict]:
    """All hash-pinned weight files: {label, path, sha256}.

    Download and load paths already verify them (`fetch` -> `verify_sha256`,
    `verify_installed` before load). This list exists for *post-hoc* checks:
    system diagnostics need to confirm installed files still match upstream, and
    the offline model pack builder must avoid copying corrupt weights. Keeping
    one list avoids drift between the two.

    Covers only files fetched by this module's download path; huggingface_hub
    weights (CLIP / DINOv2 / Florence) use its own etag and blob cache integrity.

    In-function imports are deliberate: `pose` and `face` both import this module
    and transitively pull in numpy and PIL, which callers simply downloading a
    file should not pay for.
    """
    from . import face, minor_guard, nudenet, ocr, pose

    items = [{"label": f"buffalo_l/{name}", "path": face.MODEL_DIR / name,
              "sha256": digest}
             for name, digest in face.FILE_SHA256.items()]
    items += [{"label": f"pose/{name}.onnx", "path": pose._model_path(name),
               "sha256": digest}
              for name, digest in pose.ONNX_SHA256.items()]
    items.append({"label": f"nudenet/{nudenet.MODEL['filename']}", "path": nudenet.model_path(),
                  "sha256": nudenet.MODEL["sha256"]})
    items += [{"label": f"ocr/{spec['filename']}", "path": ocr.model_path(part), "sha256": spec["sha256"]}
              for part, spec in ocr.FILES.items()]
    items.append({"label": f"yunet/{minor_guard.FACE_DETECTOR['filename']}",
                  "path": minor_guard.detector_path(),
                  "sha256": minor_guard.FACE_DETECTOR["sha256"]})
    items += [{"label": f"{minor_guard.AGE_MODEL['key']}/{name}",
               "path": minor_guard.model_dir() / name, "sha256": digest}
              for name, (digest, _) in minor_guard.AGE_MODEL["files"].items()]
    return items


# ---------- File download (resume + retry) ----------

def fetch(url: str, dest: Path, *, expected_bytes: int | None = None,
          sha256: str | None = None,
          progress_cb: Callable[[dict], None] | None = None,
          retries: int = DEFAULT_RETRIES, timeout: int = DEFAULT_TIMEOUT,
          sleep: Callable[[float], None] = time.sleep,
          headers: dict[str, str] | None = None) -> Path:
    """Download `url` to `dest`, resuming and retrying transient failures.

    The partial file (`dest.part`) is kept between attempts *and* between runs,
    so a user on a flaky connection makes progress every time instead of
    restarting a 275MB download from zero. It is only removed once the bytes
    are safely renamed into place, or when the server turns out not to support
    ranged requests.

    When `sha256` is given the completed bytes are verified *before* they are
    renamed into `dest`, so a mismatched file never exists under its real name
    for another thread — or the next run's "already downloaded?" check — to
    pick up. A mismatch also deletes the partial file: resuming onto a bad
    prefix would fail the same way forever, so the retry has to start clean.

    `headers` are sent with every attempt (a GitHub release asset, for one,
    only turns into bytes with ``Accept: application/octet-stream``); the
    User-Agent and Range headers this function owns are added on top.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if expected_bytes:
        ensure_space(expected_bytes, dest.parent)

    last: BaseException | None = None
    corrupt_attempts = 0
    range_reset_done = False
    extra_headers = dict(headers or {})
    attempt = 0
    while attempt <= retries:
        resume_from = part.stat().st_size if part.exists() else 0
        headers = {**extra_headers, "User-Agent": USER_AGENT}
        if resume_from:
            headers["Range"] = f"bytes={resume_from}-"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                partial = response.status == 206
                if resume_from and not partial:
                    # Server does not support range requests; restart from zero.
                    resume_from = 0
                length = int(response.headers.get("Content-Length") or 0)
                total = (resume_from + length) if length else (expected_bytes or 0)
                mode = "ab" if (resume_from and partial) else "wb"
                done = resume_from if mode == "ab" else 0
                with part.open(mode) as out:
                    while True:
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if progress_cb:
                            progress_cb({"phase": "downloading_model",
                                         "downloaded": done, "download_total": total})
                if total and done < total:
                    raise ConnectionResetError(
                        f"connection closed after {done}/{total} bytes")
            if sha256:
                if progress_cb:
                    progress_cb({"phase": "verifying_model"})
                try:
                    verify_sha256(part, sha256, dest.name)
                except DownloadError:
                    # Keeping a corrupt prefix would make every resumed attempt fail identically.
                    part.unlink(missing_ok=True)
                    raise
            os.replace(part, dest)
            return dest
        except BaseException as exc:                       # noqa: BLE001
            last = exc
            if (isinstance(exc, urllib.error.HTTPError) and exc.code == 416
                    and resume_from > 0 and not range_reset_done):
                # .part is >= remote size (file replaced or rename failed): clear and restart from zero once.
                part.unlink(missing_ok=True)
                range_reset_done = True
                continue
            code = classify(exc)
            if code in ("disk_full", "permission", "not_found"):
                message, hint = _messages(code)
                raise DownloadError(message, code=code, hint=hint) from exc
            if code == "corrupt":
                # One fresh redownload rules out transport corruption; a second failure means
                # the source itself serves different bytes, so stop re-fetching hundreds of MB.
                corrupt_attempts += 1
                if corrupt_attempts > 1:
                    raise
            if code == "unknown" and not isinstance(
                    exc, (OSError, urllib.error.URLError, urllib.error.HTTPError)):
                raise
            if attempt >= retries:
                break
            # Exponential backoff: drops are usually transient, avoid hammering a broken link.
            wait = min(2 ** attempt, 8)
            if progress_cb:
                progress_cb({"phase": "retrying_download", "attempt": attempt + 1,
                             "retries": retries, "wait_seconds": wait,
                             "reason": explain(exc)})
            sleep(wait)
            attempt += 1

    code = classify(last) if last else "unknown"
    if code == "unknown":
        raise DownloadError(tr("下載失敗:{reason}", reason=last), code=code,
                            hint=tr("重試一次通常就會成功;若持續失敗請附上診斷報告。"))
    message, hint = _messages(code)
    raise DownloadError(message, code=code, hint=hint) from last


# ---------- Connectivity probe (explicit opt-in) ----------

def probe(url: str | None = None, timeout: int = 8) -> dict:
    """Check that a download host answers. Called only from an explicit user
    action — the app makes no unsolicited outbound request."""
    target = validate_endpoint(url) if url is not None else endpoint().rstrip("/")
    if not target.startswith(("http://", "https://")):
        raise ValueError(tr("鏡像網址必須以 http:// 或 https:// 開頭"))
    request = urllib.request.Request(target, method="HEAD",
                                     headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return {"ok": True, "url": target, "status": response.status,
                    "message": tr("可以連線(HTTP {status})", status=response.status)}
    except Exception as exc:                               # noqa: BLE001
        return {"ok": False, "url": target, "code": classify(exc),
                "message": explain(exc)}
