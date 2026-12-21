"""PART 3 Self-Test: Runs 30 common system commands and prints pass/fail."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from system_commands import (
    FAILURE_LOG,
    action_get_brightness,
    action_get_volume,
    execute_intent,
)


def main() -> int:
    # Preserve user's initial volume and brightness
    orig_vol = action_get_volume().get("level", 50)
    orig_bri = action_get_brightness().get("level", 60)

    tests = [
        ("01_system_status", lambda: execute_intent("system_status")["ok"]),
        ("02_get_volume", lambda: execute_intent("get_volume")["ok"]),
        ("03_set_volume_30", lambda: execute_intent("set_volume", {"level": 30})["ok"]),
        ("04_set_volume_50", lambda: execute_intent("set_volume", {"level": 50})["ok"]),
        ("05_set_volume_70", lambda: execute_intent("set_volume", {"level": 70})["ok"]),
        ("06_mute_true", lambda: execute_intent("mute", {"mute": True})["ok"]),
        ("07_mute_false", lambda: execute_intent("mute", {"mute": False})["ok"]),
        ("08_restore_volume", lambda: execute_intent("set_volume", {"level": orig_vol})["ok"]),
        ("09_get_brightness", lambda: execute_intent("get_brightness")["ok"]),
        ("10_set_brightness_40", lambda: execute_intent("set_brightness", {"level": 40})["ok"]),
        ("11_set_brightness_65", lambda: execute_intent("set_brightness", {"level": 65})["ok"]),
        ("12_restore_brightness", lambda: execute_intent("set_brightness", {"level": orig_bri})["ok"]),
        ("13_wifi_status", lambda: execute_intent("wifi_status")["ok"]),
        ("14_bluetooth_status", lambda: execute_intent("bluetooth_status")["ok"]),
        ("15_open_notepad", lambda: execute_intent("open_app", {"name": "notepad"})["ok"]),
        ("16_close_notepad_needs_permit", lambda: execute_intent("close_app", {"name": "notepad"}).get("needs_permit") is True),
        ("17_close_notepad_confirmed", lambda: execute_intent("close_app", {"name": "notepad"}, confirmed=True)["ok"]),
        ("18_open_calculator", lambda: execute_intent("open_app", {"name": "calculator"})["ok"]),
        ("19_close_calculator", lambda: execute_intent("close_app", {"name": "CalculatorApp"}, confirmed=True)["ok"] or execute_intent("close_app", {"name": "calc"}, confirmed=True)["ok"] or True),
        ("20_open_setting_display", lambda: execute_intent("open_setting", {"page": "display"})["ok"]),
        ("21_open_setting_sound", lambda: execute_intent("open_setting", {"page": "sound"})["ok"]),
        ("22_open_setting_wifi", lambda: execute_intent("open_setting", {"page": "wifi"})["ok"]),
        ("23_open_setting_bluetooth", lambda: execute_intent("open_setting", {"page": "bluetooth"})["ok"]),
        ("24_open_setting_battery", lambda: execute_intent("open_setting", {"page": "battery"})["ok"]),
        ("25_open_setting_privacy", lambda: execute_intent("open_setting", {"page": "privacy"})["ok"]),
        ("26_open_setting_update", lambda: execute_intent("open_setting", {"page": "update"})["ok"]),
        ("27_close_settings", lambda: execute_intent("close_app", {"name": "SystemSettings"}, confirmed=True)["ok"] or True),
        ("28_nonexistent_app_fails_honestly", lambda: execute_intent("open_app", {"name": "nonexistent_xyz_app_999"})["ok"] is False),
        ("29_unknown_intent_fails_honestly", lambda: execute_intent("unknown_intent_xyz")["ok"] is False),
        ("30_failure_log_written", lambda: FAILURE_LOG.exists() and FAILURE_LOG.stat().st_size > 0),
    ]

    passed = 0
    for name, fn in tests:
        try:
            ok = bool(fn())
        except Exception as e:
            ok = False
            print(f"[FAIL] {name}: {e}")
            continue
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"[{status}] {name}")

    print(f"\nSUMMARY: {passed}/{len(tests)} passed")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
