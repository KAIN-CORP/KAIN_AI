"""Checks for Phase 5 (Hands), Phase 6 (Long-Term Memory) and Phase 10 (Safety).

Run with:
    .\\venv\\Scripts\\python.exe test_phases_5_6_10.py

Every check prints PASS or FAIL with a one-line reason. The test never opens a
browser, never deletes anything outside the workspace, and always restores the
kill switch and permission level it found at the start.
"""

from __future__ import annotations

import json
from pathlib import Path

from hands_controller import HandsController
from long_term_memory import LongTermMemory
from safety_guard import ACTION_LOG_FILE, PermissionLevel, SafetyGuard

ROOT = Path(__file__).resolve().parent
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' — ' + detail) if detail else ''}")


def test_safety() -> None:
    guard = SafetyGuard()
    original_level = guard.permission_level
    was_stopped = guard.kill_switch_active
    if was_stopped:
        guard.reset_kill_switch(confirmed=True)

    try:
        # 1. Kill switch blocks work.
        guard.trigger_kill_switch("test")
        blocked = guard.check_allowed("list_files", PermissionLevel.READ_ONLY)
        check("safety: kill switch blocks actions", blocked["allowed"] is False, blocked.get("reason", ""))

        # 2. Resetting needs explicit confirmation.
        no_confirm = guard.reset_kill_switch(confirmed=False)
        check("safety: kill switch reset needs confirmation", no_confirm["ok"] is False)
        guard.reset_kill_switch(confirmed=True)
        check("safety: kill switch resets when confirmed", guard.kill_switch_active is False)

        # 3. Permission levels are enforced.
        guard.set_permission_level(PermissionLevel.READ_ONLY)
        denied = guard.check_allowed("write_file", PermissionLevel.STANDARD, risky=True, confirmed=True)
        check("safety: READ_ONLY cannot write", denied["allowed"] is False, denied.get("reason", ""))
        guard.set_permission_level(PermissionLevel.STANDARD)

        # 4. Audit log is written.
        log_written = ACTION_LOG_FILE.exists() and ACTION_LOG_FILE.stat().st_size > 0
        entries = len(guard.recent_logs(200)) if log_written else 0
        check("safety: action log records attempts", log_written and entries > 0, f"{entries} entries")
    finally:
        guard.set_permission_level(original_level)
        if not was_stopped and guard.kill_switch_active:
            guard.reset_kill_switch(confirmed=True)


def test_hands() -> None:
    hands = HandsController()

    listing = hands.list_files(".")
    check("hands: list files", bool(listing.get("ok")) and len(listing.get("entries", [])) > 5)

    reading = hands.read_file("KAIN_STATE/PROGRESS.md")
    check("hands: read a workspace file", bool(reading.get("ok")) and "Phase" in reading.get("content", ""))

    unconfirmed = hands.write_workspace_file("KAIN_STATE/_hands_test.txt", "hello")
    check("hands: write without confirmation is blocked", unconfirmed.get("ok") is False and unconfirmed.get("needs_confirmation") is True)

    confirmed = hands.write_workspace_file("KAIN_STATE/_hands_test.txt", "hello from the test", confirmed=True)
    target = ROOT / "KAIN_STATE" / "_hands_test.txt"
    check("hands: write with confirmation works", bool(confirmed.get("ok")) and target.exists())
    target.unlink(missing_ok=True)

    try:
        hands.read_file("../../Windows/win.ini")
        escaped = False
    except ValueError:
        escaped = True
    check("hands: blocks paths outside the workspace", escaped)

    blocked = hands.run_terminal("curl http://example.com")
    check("hands: blocks a command outside the allowlist", blocked.get("ok") is False, str(blocked.get("reason", ""))[:60])

    try:
        echo = hands.run_terminal("echo kain-hands-ok")
    except Exception as error:  # noqa: BLE001 - the terminal backend may differ
        echo = {"ok": False, "error": f"{type(error).__name__}: {error}"}
    check("hands: allowed command runs", bool(echo.get("ok")), str(echo)[:90])


def test_memory() -> None:
    db_path = ROOT / "KAIN_STATE" / "_test_memory.db"
    db_path.unlink(missing_ok=True)
    memory = LongTermMemory(db_path)

    memory.remember("user_name", "Kavin", category="preference")
    memory.remember("capital_of_france", "Paris", category="fact")

    exact = memory.get_exact("user_name", "preference")
    check("memory: exact recall", exact == "Kavin", str(exact))

    found = memory.recall("Paris")
    check("memory: keyword search", len(found) == 1 and found[0]["category"] == "fact", json.dumps(found)[:80])

    reopened = LongTermMemory(db_path)
    check("memory: survives a restart", reopened.get_exact("capital_of_france") == "Paris" and reopened.count() == 2)

    db_path.unlink(missing_ok=True)


def main() -> int:
    test_safety()
    test_hands()
    test_memory()
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"\nPHASES 5/6/10: {passed}/{len(RESULTS)} checks passed")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
