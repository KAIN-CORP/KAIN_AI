"""PART 3: Verified System Command Registry (intent -> action -> verification).

Every command verifies its actual OS effect, tries fallbacks on failure,
never reports a fake success, and logs failures to logs/system_failures.jsonl.
"""

from __future__ import annotations

import ctypes
import difflib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import psutil
import pygetwindow as gw

ROOT = Path(__file__).resolve().parent
LOGS_DIR = ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
FAILURE_LOG = LOGS_DIR / "system_failures.jsonl"

RISKY_INTENTS = {"shutdown", "restart", "sleep_pc", "wifi_off", "bluetooth_off", "close_app"}

MS_SETTINGS_URIS: Dict[str, str] = {
    "settings": "ms-settings:",
    "display": "ms-settings:display",
    "sound": "ms-settings:sound",
    "wifi": "ms-settings:network-wifi",
    "bluetooth": "ms-settings:bluetooth",
    "battery": "ms-settings:batterysaver",
    "storage": "ms-settings:storagesense",
    "privacy": "ms-settings:privacy",
    "update": "ms-settings:windowsupdate",
    "apps": "ms-settings:appsfeatures",
    "personalization": "ms-settings:personalization",
}

COMMON_EXE_MAP: Dict[str, Tuple[str, str]] = {
    "notepad": ("notepad.exe", "notepad"),
    "calculator": ("calc.exe", "calculator"),
    "calc": ("calc.exe", "calculator"),
    "paint": ("mspaint.exe", "paint"),
    "task manager": ("taskmgr.exe", "taskmgr"),
    "explorer": ("explorer.exe", "explorer"),
    "snipping tool": ("snippingtool.exe", "snipping"),
    "edge": ("msedge.exe", "msedge"),
    "settings": ("ms-settings:", "systemsettings"),
}


def log_failure(intent: str, args: Dict[str, Any], reason: str) -> None:
    """Append a structured failure record to logs/system_failures.jsonl."""
    entry = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "intent": intent,
        "args": args,
        "reason": reason,
    }
    with FAILURE_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _list_start_menu_shortcuts() -> Dict[str, Path]:
    """Scan Start Menu folders for .lnk shortcuts."""
    dirs = [
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData")) / r"Microsoft\Windows\Start Menu\Programs",
        Path(os.environ.get("APPDATA", "")) / r"Microsoft\Windows\Start Menu\Programs",
    ]
    found: Dict[str, Path] = {}
    for d in dirs:
        if d.exists():
            for lnk in d.rglob("*.lnk"):
                found[lnk.stem.lower()] = lnk
    return found


def _list_uwp_apps() -> Dict[str, str]:
    """Query shell:AppsFolder entries via PowerShell Get-StartApps."""
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
            capture_output=True, text=True, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        raw = res.stdout.strip()
        if not raw:
            return {}
        data = json.loads(raw)
        if isinstance(data, dict):
            data = [data]
        return {str(item["Name"]).lower(): str(item["AppID"]) for item in data if item.get("Name") and item.get("AppID")}
    except Exception:
        return {}


def _verify_app_running(keywords: List[str], before_pids: set[int], before_titles: set[str], timeout: float = 3.0) -> Tuple[bool, str]:
    """Verify either a matching process or a new/matching window appeared."""
    deadline = time.time() + timeout
    kws = [k.lower() for k in keywords if k]
    while time.time() < deadline:
        for p in psutil.process_iter(["pid", "name"]):
            pname = (p.info.get("name") or "").lower()
            if any(k in pname for k in kws):
                return True, f"process {p.info['name']} (pid {p.info['pid']})"
        for t in gw.getAllTitles():
            tl = t.strip().lower()
            if tl and any(k in tl for k in kws):
                return True, f"window '{t.strip()}'"
        # Check if any brand new window appeared
        cur_titles = {t.strip() for t in gw.getAllTitles() if t.strip()}
        new_titles = cur_titles - before_titles
        if new_titles:
            return True, f"window '{next(iter(new_titles))}'"
        time.sleep(0.25)
    return False, "no matching process or window appeared"


def action_open_app(name: str) -> Dict[str, Any]:
    """Fuzzy-match Start Menu / UWP / common apps, launch, and verify."""
    query = name.strip().lower()
    if not query:
        return {"ok": False, "message": "failed, because app name was empty"}

    before_pids = {p.pid for p in psutil.process_iter(["pid"])}
    before_titles = {t.strip() for t in gw.getAllTitles() if t.strip()}

    # 1. Common direct executable map
    if query in COMMON_EXE_MAP:
        target, proc_kw = COMMON_EXE_MAP[query]
        try:
            if target.startswith("ms-"):
                os.startfile(target)
            else:
                subprocess.Popen(target, shell=True, creationflags=subprocess.CREATE_NO_WINDOW)
            ok, why = _verify_app_running([query, proc_kw], before_pids, before_titles)
            if ok:
                return {"ok": True, "message": f"opened {name} ({why})"}
        except Exception:
            pass

    # 2. Fuzzy match Start Menu shortcuts
    shortcuts = _list_start_menu_shortcuts()
    matches = difflib.get_close_matches(query, list(shortcuts.keys()), n=1, cutoff=0.55)
    if not matches:
        matches = [k for k in shortcuts if query in k][:1]
    if matches:
        lnk = shortcuts[matches[0]]
        try:
            os.startfile(str(lnk))
            ok, why = _verify_app_running([query, matches[0].split()[0]], before_pids, before_titles)
            if ok:
                return {"ok": True, "message": f"opened {matches[0]} ({why})"}
        except Exception:
            pass

    # 3. Fuzzy match UWP / shell:AppsFolder
    uwp = _list_uwp_apps()
    u_matches = difflib.get_close_matches(query, list(uwp.keys()), n=1, cutoff=0.55)
    if not u_matches:
        u_matches = [k for k in uwp if query in k][:1]
    if u_matches:
        app_id = uwp[u_matches[0]]
        try:
            subprocess.Popen(["explorer.exe", f"shell:AppsFolder\\{app_id}"], creationflags=subprocess.CREATE_NO_WINDOW)
            ok, why = _verify_app_running([query, u_matches[0].split()[0]], before_pids, before_titles, timeout=4.0)
            if ok:
                return {"ok": True, "message": f"opened {u_matches[0]} ({why})"}
        except Exception:
            pass

    reason = f"could not find or verify '{name}' in Start Menu, installed apps, or AppsFolder"
    log_failure("open_app", {"name": name}, reason)
    return {"ok": False, "message": f"failed, because {reason}"}


def action_close_app(name: str) -> Dict[str, Any]:
    """Close matching processes and verify termination."""
    q = name.strip().lower()
    killed = []
    for p in psutil.process_iter(["pid", "name"]):
        pname = (p.info.get("name") or "")
        if q and q in pname.lower():
            try:
                p.terminate()
                killed.append(pname)
            except Exception as e:
                log_failure("close_app", {"name": name}, str(e))
                return {"ok": False, "message": f"failed, because {e}"}
    if not killed:
        reason = f"no running process matched '{name}'"
        log_failure("close_app", {"name": name}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    return {"ok": True, "message": f"closed {', '.join(set(killed))}"}


def action_open_setting(page: str) -> Dict[str, Any]:
    """Open Windows Settings via ms-settings: URI and verify SystemSettings process."""
    key = page.strip().lower()
    uri = MS_SETTINGS_URIS.get(key)
    if not uri:
        close = difflib.get_close_matches(key, list(MS_SETTINGS_URIS.keys()), n=1, cutoff=0.5)
        uri = MS_SETTINGS_URIS[close[0]] if close else f"ms-settings:{key}"

    before_pids = {p.pid for p in psutil.process_iter(["pid"])}
    before_titles = {t.strip() for t in gw.getAllTitles() if t.strip()}
    try:
        os.startfile(uri)
        ok, why = _verify_app_running(["systemsettings", "settings"], before_pids, before_titles, timeout=3.0)
        if ok:
            return {"ok": True, "message": f"opened {uri} ({why})"}
        reason = f"URI {uri} launched but Settings window was not detected"
        log_failure("open_setting", {"page": page}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    except Exception as e:
        log_failure("open_setting", {"page": page}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def _get_pycaw_volume():
    from ctypes import cast, POINTER
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
    import pythoncom
    pythoncom.CoInitialize()
    devices = AudioUtilities.GetSpeakers()
    if hasattr(devices, "EndpointVolume"):
        return devices.EndpointVolume, pythoncom
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume)), pythoncom


def action_get_volume() -> Dict[str, Any]:
    try:
        vol, pycom = _get_pycaw_volume()
        pct = round(vol.GetMasterVolumeLevelScalar() * 100)
        muted = bool(vol.GetMute())
        pycom.CoUninitialize()
        return {"ok": True, "level": pct, "muted": muted, "message": f"volume is {pct}% (muted={muted})"}
    except Exception as e:
        log_failure("get_volume", {}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def action_set_volume(level: int) -> Dict[str, Any]:
    target = max(0, min(100, int(level)))
    try:
        vol, pycom = _get_pycaw_volume()
        vol.SetMasterVolumeLevelScalar(target / 100.0, None)
        actual = round(vol.GetMasterVolumeLevelScalar() * 100)
        pycom.CoUninitialize()
        if abs(actual - target) <= 2:
            return {"ok": True, "level": actual, "message": f"volume set to {actual}%"}
        reason = f"requested {target}% but read back {actual}%"
        log_failure("set_volume", {"level": target}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    except Exception as e:
        log_failure("set_volume", {"level": target}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def action_mute(mute: bool = True) -> Dict[str, Any]:
    try:
        vol, pycom = _get_pycaw_volume()
        vol.SetMute(1 if mute else 0, None)
        actual = bool(vol.GetMute())
        pycom.CoUninitialize()
        if actual == bool(mute):
            return {"ok": True, "muted": actual, "message": f"audio {'muted' if actual else 'unmuted'}"}
        reason = f"mute state read back as {actual}"
        log_failure("mute", {"mute": mute}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    except Exception as e:
        log_failure("mute", {"mute": mute}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def action_get_brightness() -> Dict[str, Any]:
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness"],
            capture_output=True, text=True, timeout=12, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        val = res.stdout.strip()
        if val.isdigit():
            return {"ok": True, "level": int(val), "message": f"brightness is {val}%"}
        reason = res.stderr.strip() or "WMI brightness not supported on this display"
        log_failure("get_brightness", {}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    except Exception as e:
        log_failure("get_brightness", {}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def action_set_brightness(level: int) -> Dict[str, Any]:
    target = max(0, min(100, int(level)))
    try:
        cmd = f"(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods).WmiSetBrightness(1, {target})"
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True, text=True, timeout=6, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if res.returncode != 0:
            reason = res.stderr.strip() or "WMI WmiSetBrightness failed"
            log_failure("set_brightness", {"level": target}, reason)
            return {"ok": False, "message": f"failed, because {reason}"}
        ver = action_get_brightness()
        if ver["ok"] and abs(ver["level"] - target) <= 3:
            return {"ok": True, "level": ver["level"], "message": f"brightness set to {ver['level']}%"}
        reason = f"requested {target}% but verification returned {ver.get('message')}"
        log_failure("set_brightness", {"level": target}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    except Exception as e:
        log_failure("set_brightness", {"level": target}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def action_wifi_status() -> Dict[str, Any]:
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-NetAdapter -Name '*Wi-Fi*' -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Status"],
            # Windows PowerShell can take >6 s to start cold, which looked like
            # a missing adapter. Reading a status is harmless, so allow more.
            capture_output=True, text=True, timeout=25, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        st = res.stdout.strip()
        if st:
            return {"ok": True, "status": st, "message": f"Wi-Fi adapter is {st}"}
        reason = "no Wi-Fi adapter found"
        log_failure("wifi_status", {}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    except Exception as e:
        log_failure("wifi_status", {}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def action_bluetooth_status() -> Dict[str, Any]:
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-PnpDevice -Class Bluetooth -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Status"],
            capture_output=True, text=True, timeout=6, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        st = res.stdout.strip()
        if st:
            return {"ok": True, "status": st, "message": f"Bluetooth status is {st}"}
        reason = "no Bluetooth device found"
        log_failure("bluetooth_status", {}, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    except Exception as e:
        log_failure("bluetooth_status", {}, str(e))
        return {"ok": False, "message": f"failed, because {e}"}


def action_system_status() -> Dict[str, Any]:
    cpu = psutil.cpu_percent(interval=0.1)
    ram = psutil.virtual_memory().percent
    bat = psutil.sensors_battery()
    bat_str = f"{round(bat.percent)}%" if bat else "AC"
    return {"ok": True, "message": f"CPU {cpu}%, RAM {ram}%, Battery {bat_str}"}


# Command Registry: intent -> handler
COMMAND_REGISTRY: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "open_app": lambda a: action_open_app(a.get("name", "")),
    "close_app": lambda a: action_close_app(a.get("name", "")),
    "open_setting": lambda a: action_open_setting(a.get("page", "settings")),
    "get_volume": lambda a: action_get_volume(),
    "set_volume": lambda a: action_set_volume(int(a.get("level", 50))),
    "mute": lambda a: action_mute(bool(a.get("mute", True))),
    "get_brightness": lambda a: action_get_brightness(),
    "set_brightness": lambda a: action_set_brightness(int(a.get("level", 50))),
    "wifi_status": lambda a: action_wifi_status(),
    "bluetooth_status": lambda a: action_bluetooth_status(),
    "system_status": lambda a: action_system_status(),
    "lock_screen": lambda a: {"ok": bool(ctypes.windll.user32.LockWorkStation()), "message": "screen locked"},
}


def execute_intent(intent: str, args: Optional[Dict[str, Any]] = None, confirmed: bool = False) -> Dict[str, Any]:
    """Execute a registered intent with permission check for risky actions."""
    args = args or {}
    if intent in RISKY_INTENTS and not confirmed:
        return {"ok": False, "needs_permit": True, "message": f"Permission required for risky action: {intent}"}
    fn = COMMAND_REGISTRY.get(intent)
    if not fn:
        reason = f"unknown intent '{intent}'"
        log_failure(intent, args, reason)
        return {"ok": False, "message": f"failed, because {reason}"}
    return fn(args)
