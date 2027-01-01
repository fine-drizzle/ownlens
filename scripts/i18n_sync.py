"""Sync translatable source strings into static/i18n/<lang>.json and validate catalogs.

    python scripts/i18n_sync.py              # Sync and report missing entries per language
    python scripts/i18n_sync.py --check      # Check only; exit 1 on missing strings or param mismatches
    python scripts/i18n_sync.py --todo en    # Print untranslated strings for English (JSON with locations)
    python scripts/i18n_sync.py --merge en done.json   # Merge translated {source: translation} into catalog
    python scripts/i18n_sync.py --prune      # Drop entries no longer referenced in source while syncing

Source string extraction (see app/i18n.py header):
  static/*.js        tr("…") / trFn("…") / tr('…') / tr(`…`) (no ${…} inside backticks)
  app/**/*.py        tr("…") / N_("…") / i18n.tr("…")
A null catalog value means untranslated (UI shows the source string); values may also be {"one": …, "other": …}.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.i18n import CATALOG_DIR, LANGUAGES, SOURCE_LANG  # noqa: E402

TARGETS = [code for code, _ in LANGUAGES if code != SOURCE_LANG]
PARAM = re.compile(r"\{(\w+)\}")

# Disallow identifier characters or '.' before tr(/trFn( to exclude x.tr(, attr(, etc.
JS_CALL = re.compile(
    r"""(?<![\w$.])(?:tr|trFn)\(\s*(?:"((?:[^"\\\n]|\\.)*)"|'((?:[^'\\\n]|\\.)*)'|`((?:[^`\\$]|\\.|\$(?!\{))*)`)\s*[,)]""")
_JS_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.S)
_JS_LINE_COMMENT = re.compile(r"(?m)^\s*//.*$")
_JS_ESC = re.compile(r"\\(u\{[0-9a-fA-F]+\}|u[0-9a-fA-F]{4}|x[0-9a-fA-F]{2}|.)", re.S)
_SIMPLE = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0"}


def js_unescape(s: str) -> str:
    def sub(m):
        e = m.group(1)
        if e.startswith("u{"):
            return chr(int(e[2:-1], 16))
        if e[0] in "ux" and len(e) > 1:
            return chr(int(e[1:], 16))
        if e == "\n":
            return ""
        return _SIMPLE.get(e, e)
    return _JS_ESC.sub(sub, s)


def js_files() -> list[Path]:
    return sorted(p for p in (ROOT / "static").glob("*.js"))


def py_files() -> list[Path]:
    return sorted(p for p in (ROOT / "app").rglob("*.py") if "__pycache__" not in p.parts)


def extract() -> dict[str, list[str]]:
    """{source: [locations...]} in order of first appearance."""
    found: dict[str, list[str]] = {}

    def add(text: str, where: str) -> None:
        if text:
            found.setdefault(text, []).append(where)

    for path in js_files():
        src = path.read_text(encoding="utf-8")
        # Ignore examples inside comments; preserve newline counts so line numbers stay accurate.
        src = _JS_BLOCK_COMMENT.sub(lambda m: "\n" * m.group(0).count("\n"), src)
        src = _JS_LINE_COMMENT.sub("", src)
        for m in JS_CALL.finditer(src):
            raw = next(g for g in m.groups() if g is not None)
            line = src.count("\n", 0, m.start()) + 1
            add(js_unescape(raw), f"{path.relative_to(ROOT).as_posix()}:{line}")
    for path in py_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
            if name not in ("tr", "N_"):
                continue
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                add(arg.value, f"{rel}:{node.lineno}")
    return found


def load(lang: str) -> dict:
    path = CATALOG_DIR / f"{lang}.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save(lang: str, data: dict) -> None:
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=1) + "\n"
    (CATALOG_DIR / f"{lang}.json").write_text(text, encoding="utf-8", newline="\n")


def params_of(text) -> set[str]:
    if isinstance(text, dict):
        out = set()
        for v in text.values():
            out |= params_of(v)
        return out
    return set(PARAM.findall(text or ""))


def problems(lang: str, catalog: dict, keys: dict) -> list[str]:
    out = []
    for src, value in catalog.items():
        if value in (None, ""):
            continue
        if isinstance(value, dict):
            if "other" not in value:
                out.append(f"[{lang}] 複數形缺 other:{src!r}")
            # Plural forms may omit {n} (e.g. "one photo").
            want = params_of(src) - {"n"}
            got = params_of(value) - {"n"}
        else:
            want, got = params_of(src), params_of(value)
        if want != got:
            out.append(f"[{lang}] 參數對不上 {sorted(want)} ≠ {sorted(got)}:{src!r} → {value!r}")
        # rich() in composition.js splits <b>…</b> and <i></i> back into elements; preserve matching tags.
        for value_text in (value.values() if isinstance(value, dict) else [value]):
            for tag in ("<b>", "</b>", "<i></i>"):
                if src.count(tag) != value_text.count(tag):
                    out.append(f"[{lang}] 標記 {tag} 數量對不上:{src!r} → {value_text!r}")
                    break
    return out


def sync(prune: bool) -> int:
    keys = extract()
    status = 0
    for lang in TARGETS:
        old = load(lang)
        new = {src: old.get(src) for src in keys}
        stale = [k for k in old if k not in keys]
        if not prune:
            for k in stale:
                new[k] = old[k]
        save(lang, new)
        missing = sum(1 for k in keys if new.get(k) in (None, ""))
        print(f"{lang}: {len(keys)} 條,未翻 {missing}"
              + (f",程式已不用 {len(stale)}{'(已刪)' if prune else ''}" if stale else ""))
        for p in problems(lang, new, keys):
            print("  " + p)
            status = 1
    return status


def check() -> int:
    keys = extract()
    status = 0
    for lang in TARGETS:
        cat = load(lang)
        missing = [k for k in keys if cat.get(k) in (None, "")]
        probs = problems(lang, cat, keys)
        print(f"{lang}: 未翻 {len(missing)} / {len(keys)}")
        for p in probs:
            print("  " + p)
        if missing or probs:
            status = 1
    return status


def todo(lang: str) -> int:
    keys = extract()
    cat = load(lang)
    out = {k: where[:3] for k, where in keys.items() if cat.get(k) in (None, "")}
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def merge(lang: str, path: str) -> int:
    done = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = extract()
    cat = load(lang)
    unknown = [k for k in done if k not in keys and k not in cat]
    for k, v in done.items():
        if k in keys or k in cat:
            cat[k] = v
    save(lang, cat)
    print(f"{lang}: 併入 {len(done) - len(unknown)} 條" + (f",{len(unknown)} 條原文不在程式裡(略過)" if unknown else ""))
    for k in unknown[:20]:
        print(f"  略過:{k!r}")
    probs = problems(lang, {k: cat[k] for k in done if k in cat}, keys)
    for p in probs:
        print("  " + p)
    return 1 if probs else 0


def main() -> int:
    # Ensure Chinese status output does not fail on Windows cp1252 consoles.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--prune", action="store_true")
    ap.add_argument("--todo", metavar="LANG")
    ap.add_argument("--merge", nargs=2, metavar=("LANG", "FILE"))
    args = ap.parse_args()
    if args.check:
        return check()
    if args.todo:
        return todo(args.todo)
    if args.merge:
        return merge(*args.merge)
    return sync(args.prune)


if __name__ == "__main__":
    sys.exit(main())
