"""i18n catalog completeness & extraction checks (BUG-17)."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import i18n_sync  # noqa: E402


def test_i18n_sync_check_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "i18n_sync.py"), "--check"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=ROOT,
    )
    assert proc.returncode == 0, f"i18n_sync --check failed:\n{proc.stdout}\n{proc.stderr}"
    for lang in i18n_sync.TARGETS:
        assert f"{lang}: 未翻 0 /" in proc.stdout


def test_i18n_extracts_trfn_and_auth_and_image_search_keys():
    keys = i18n_sync.extract()
    # trFn keys from static/v2-guides.js
    assert "看圖按 1 · 2 · 3" in keys
    assert "覆核區段" in keys
    assert "教學示意" in keys
    # M2 auth strings & M3 image search strings
    assert "密碼至少需要 4 個字元。" in keys
    assert "密碼錯誤。" in keys
    assert "{name} 不是圖片。以圖搜圖只吃單一張圖片檔。" in keys
    assert "這個檔案" in keys


def test_all_catalogs_have_no_null_or_empty_values_and_consistent_placeholders():
    keys = i18n_sync.extract()
    for lang in i18n_sync.TARGETS:
        raw = json.loads((ROOT / "static" / "i18n" / f"{lang}.json").read_text(encoding="utf-8"))
        empty_keys = [k for k, v in raw.items() if v in (None, "")]
        assert not empty_keys, f"{lang}.json has untranslated/null entries: {empty_keys[:10]}"
        missing = [k for k in keys if raw.get(k) in (None, "")]
        assert not missing, f"{lang}.json missing extracted keys: {missing[:10]}"
        probs = i18n_sync.problems(lang, raw, keys)
        assert not probs, f"{lang}.json placeholder/tag problems: {probs[:10]}"
