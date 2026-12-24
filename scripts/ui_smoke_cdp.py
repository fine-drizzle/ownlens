"""Small authenticated UI smoke test using an installed Chromium browser.

This intentionally avoids Selenium/Playwright so it can run with the project's
existing ``uvicorn[standard]`` dependencies.  It only drives a caller-supplied
local URL and never touches application data directly.
"""
from __future__ import annotations

import argparse
import json
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class CDP:
    def __init__(self, ws_url: str, origin: str):
        self.ws = connect(ws_url, origin=origin, open_timeout=5)
        self.next_id = 1
        self.exceptions: list[str] = []

    def call(self, method: str, params: dict | None = None) -> dict:
        msg_id = self.next_id
        self.next_id += 1
        self.ws.send(json.dumps({"id": msg_id, "method": method,
                                 "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv(timeout=10))
            if msg.get("method") == "Runtime.exceptionThrown":
                detail = msg.get("params", {}).get("exceptionDetails", {})
                self.exceptions.append(detail.get("text", "JavaScript exception"))
            if msg.get("id") == msg_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method}: {msg['error']}")
                return msg.get("result", {})

    def evaluate(self, expression: str):
        result = self.call("Runtime.evaluate", {
            "expression": expression,
            "returnByValue": True,
            "awaitPromise": True,
        })
        remote = result.get("result", {})
        if remote.get("subtype") == "error":
            raise RuntimeError(remote.get("description", "JavaScript evaluation failed"))
        return remote.get("value")


def _wait_target(port: int, timeout: float = 10) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1) as r:
                targets = json.load(r)
            page = next((x for x in targets if x.get("type") == "page"), None)
            if page:
                return page
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("Chrome DevTools target did not become ready")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011/")
    ap.add_argument("--password", required=True)
    ap.add_argument("--chrome", default=r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    ap.add_argument(
        "--album-recommendation-fixture", action="store_true",
        help="exercise mixed selection and scene-aware album recommendations against the seeded fixture")
    args = ap.parse_args()

    chrome = Path(args.chrome)
    if not chrome.is_file():
        raise SystemExit(f"Chrome not found: {chrome}")
    port = _free_port()
    profile = tempfile.mkdtemp(prefix="lis-ui-smoke-")
    proc = subprocess.Popen([
        str(chrome), "--headless=new", "--disable-gpu", "--no-first-run",
        "--disable-default-apps", "--remote-allow-origins=*",
        f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
        args.url,
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    cdp: CDP | None = None
    try:
        target = _wait_target(port)
        cdp = CDP(target["webSocketDebuggerUrl"], f"http://127.0.0.1:{port}")
        cdp.call("Runtime.enable")
        cdp.call("Page.enable")
        cdp.call("Page.navigate", {"url": args.url})
        time.sleep(1.2)

        # Login/setup form is a controlled React input: use the native setter
        # and a real input event so React state receives the password.
        password = json.dumps(args.password)
        cdp.evaluate(f"""(() => {{
          const el = document.querySelector('input[type=password]');
          if (!el) return false;
          Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, {password});
          el.dispatchEvent(new Event('input', {{bubbles:true}}));
          setTimeout(() => el.form.requestSubmit(), 30);
          return true;
        }})()""")
        time.sleep(1.6)

        checks: dict[str, object] = {}
        checks["authenticated_shell"] = bool(cdp.evaluate(
            "document.body.innerText.includes('圖庫') && document.body.innerText.includes('設定')"))

        def open_view(label: str) -> None:
            js_label = json.dumps(label)
            clicked = cdp.evaluate(
                f"[...document.querySelectorAll('button')].find(b => b.textContent.trim()==={js_label})?.click() || true")
            if not clicked:
                raise RuntimeError(f"navigation button not found: {label}")
            time.sleep(0.8)

        open_view("圖庫")
        checks["library_explore_default"] = cdp.evaluate("""(() => {
          const s=[...document.querySelectorAll('select')].find(x =>
            [...x.options].some(o => o.value==='explore'));
          return s ? s.value : null;
        })()""") == "explore"

        if args.album_recommendation_fixture:
            checks["mixed_photo_video_selection"] = bool(cdp.evaluate("""(async () => {
              const cards=[...document.querySelectorAll('.library-main .grid .card')];
              const photo=cards.find(c => c.querySelector('.name')?.textContent.includes('recommended-photo.jpg'));
              const video=cards.find(c => c.querySelector('.media-type-badge')?.textContent.includes('影片'));
              if (!photo || !video) return false;
              photo.dispatchEvent(new MouseEvent('click', {bubbles:true, ctrlKey:true}));
              await new Promise(resolve => setTimeout(resolve, 180));
              video.dispatchEvent(new MouseEvent('click', {bubbles:true, ctrlKey:true}));
              return true;
            })()"""))
            time.sleep(1.0)
            checks["batch_album_membership"] = bool(cdp.evaluate("""(() => {
              const bar=document.querySelector('.batch-toolbar');
              if (!bar || !bar.textContent.includes('1 張照片 · 1 支影片')) return false;
              const select=bar.querySelector('select[aria-label="將選取媒體加入相簿"]');
              return [...(select?.options || [])].some(o =>
                o.textContent.includes('部分加入測試') && o.textContent.includes('已加入 1/2'));
            })()"""))

            open_view("相簿")
            opened_album = cdp.evaluate("""(() => {
              const row=[...document.querySelectorAll('.album-item')].find(x =>
                x.textContent.includes('片段主題'));
              const button=[...(row?.querySelectorAll('button') || [])].find(b =>
                b.textContent.trim()==='開啟相簿');
              button?.click();
              return Boolean(button);
            })()""")
            time.sleep(1.2)
            checks["album_recommendations_collapsed"] = bool(opened_album) and bool(cdp.evaluate("""(() => {
              const toggle=document.querySelector('.recommendation-toggle');
              return Boolean(toggle) && toggle.getAttribute('aria-expanded')!=='true' &&
                document.querySelectorAll('.recommendation-card').length===0;
            })()"""))
            cdp.evaluate("document.querySelector('.recommendation-toggle')?.click()")
            time.sleep(1.2)
            checks["album_recommendations_ready"] = bool(opened_album) and bool(cdp.evaluate("""(() => {
              const text=document.body.innerText;
              const cards=[...document.querySelectorAll('.recommendation-card')];
              return text.includes('相簿推薦') && text.includes('可用') &&
                cards.some(c => c.querySelector('.media-type-badge')?.textContent.includes('照片')) &&
                cards.some(c => c.querySelector('.media-type-badge')?.textContent.includes('影片'));
            })()"""))
            opened_video = cdp.evaluate("""(() => {
              const card=[...document.querySelectorAll('.recommendation-card')].find(c =>
                c.querySelector('.media-type-badge')?.textContent.includes('影片'));
              card?.click();
              return Boolean(card);
            })()""")
            time.sleep(2.0)
            playback = cdp.evaluate("""(() => {
              const player=document.querySelector('.video-modal video');
              return {present:Boolean(player), currentTime:player?.currentTime || 0,
                      title:document.querySelector('.player-title strong')?.textContent || ''};
            })()""")
            checks["recommendation_video_seek"] = bool(opened_video) and bool(
                playback and playback.get("present") and playback.get("currentTime", 0) >= 6.0)

        open_view("覆核")
        checks["review_workflow"] = bool(cdp.evaluate(
            "document.body.innerText.includes('高信心結果已自動寫入') && document.body.innerText.includes('逐張') && document.body.innerText.includes('批次格狀')"))

        open_view("影片")
        checks["video_sampling_curve"] = int(cdp.evaluate(
            "document.querySelectorAll('.sampling-curve svg').length")) >= 1

        open_view("設定")
        settings_text = str(cdp.evaluate("document.body.innerText"))
        checks["dino_hotplug_choices"] = all(x in settings_text for x in (
            "關閉 DINOv2", "dinov2-small", "dinov2-base", "加權 RRF"))
        checks["javascript_exceptions"] = list(cdp.exceptions)
        checks["ok"] = all(v is True for k, v in checks.items()
                           if k != "javascript_exceptions") and not cdp.exceptions
        print(json.dumps(checks, ensure_ascii=False, indent=2))
        return 0 if checks["ok"] else 1
    finally:
        if cdp:
            try:
                cdp.call("Browser.close")
            except Exception:
                pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
