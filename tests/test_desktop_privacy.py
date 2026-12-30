"""Desktop window privacy settings: hotkey validation and the settings file."""
import json
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="desktop window is Windows-only")


@pytest.fixture(scope="module")
def dw():
    pytest.importorskip("webview")
    from app import desktop_window
    return desktop_window


def test_hotkey_vk_covers_allowed_keys(dw):
    assert dw.hotkey_vk("KeyL") == 0x4C
    assert dw.hotkey_vk("Digit7") == 0x37
    assert dw.hotkey_vk("F1") == 0x70 and dw.hotkey_vk("F12") == 0x7B
    assert dw.hotkey_vk("Space") == 0x20
    for bad in ("F13", "KeyAB", "Enter", "Escape", "", "Keyl"):
        assert dw.hotkey_vk(bad) is None


def test_hotkey_needs_a_real_modifier_except_function_keys(dw):
    assert dw.normalize_hotkey({"mods": ["alt", "ctrl"], "key": "KeyL"}) == \
        {"mods": ["ctrl", "alt"], "key": "KeyL"}          # canonical modifier order
    assert dw.normalize_hotkey({"mods": [], "key": "KeyL"}) is None
    assert dw.normalize_hotkey({"mods": ["shift"], "key": "KeyL"}) is None
    assert dw.normalize_hotkey({"mods": [], "key": "F9"}) == {"mods": [], "key": "F9"}
    assert dw.normalize_hotkey({"mods": ["ctrl", "bogus"], "key": "KeyQ"}) == \
        {"mods": ["ctrl"], "key": "KeyQ"}
    assert dw.normalize_hotkey(None) is None
    assert dw.normalize_hotkey({"mods": ["ctrl"], "key": "Enter"}) is None


def test_hotkey_label(dw):
    assert dw.hotkey_label({"mods": ["ctrl", "alt"], "key": "KeyL"}) == "Ctrl+Alt+L"
    assert dw.hotkey_label({"mods": ["win"], "key": "Digit1"}) == "Win+1"
    assert dw.hotkey_label({"mods": ["ctrl"], "key": "Backquote"}) == "Ctrl+`"
    assert dw.hotkey_label(None) == ""


def test_settings_defaults_when_missing_or_broken(dw, tmp_path):
    path = tmp_path / dw.SETTINGS_FILE
    assert dw.load_settings(path) == dw.DEFAULT_SETTINGS
    path.write_text("{not json", encoding="utf-8")
    assert dw.load_settings(path) == dw.DEFAULT_SETTINGS


def test_settings_roundtrip_and_cleaning(dw, tmp_path):
    path = tmp_path / dw.SETTINGS_FILE
    dw.save_settings(path, {"minimize_to_tray": False, "lock_after_min": 15, "hotkey": None})
    assert dw.load_settings(path) == {"minimize_to_tray": False, "lock_after_min": 15, "hotkey": None}

    # Unknown lock timeout falls back to default; invalid hotkey becomes None; extra keys are dropped.
    path.write_text(json.dumps({"lock_after_min": 7, "hotkey": {"mods": [], "key": "KeyA"},
                                "extra": 1}), encoding="utf-8")
    s = dw.load_settings(path)
    assert s["lock_after_min"] == dw.DEFAULT_SETTINGS["lock_after_min"]
    assert s["hotkey"] is None
    assert "extra" not in s


def test_update_settings_rejects_invalid_hotkey_and_persists(dw, tmp_path):
    app = dw.DesktopApp(None, 8010, tmp_path)
    app.apply_hotkey = lambda: None   # avoid registering a real global hotkey during tests
    out = app.update_settings({"hotkey": {"mods": [], "key": "KeyA"}})
    assert out["error"] == "invalid_hotkey"
    assert app.settings["hotkey"] == dw.DEFAULT_SETTINGS["hotkey"]

    out = app.update_settings({"lock_after_min": 0, "minimize_to_tray": False, "nope": 1})
    assert out["lock_after_min"] == 0 and out["minimize_to_tray"] is False
    assert "nope" not in out
    saved = json.loads((tmp_path / dw.SETTINGS_FILE).read_text(encoding="utf-8"))
    assert saved == {"minimize_to_tray": False, "lock_after_min": 0,
                     "hotkey": dw.DEFAULT_SETTINGS["hotkey"]}


def test_error_html_escapes_detail(dw):
    rendered = dw._error_html("<script>alert(1)</script> & error")
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt; &amp; error" in rendered
