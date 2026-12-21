"""Option A: Mobile PWA & Secure Companion Server for KAIN.

Serves mobile_ui/ over HTTP on your local network (or Tailscale/Cloudflare Tunnel)
so phones (Android & iOS) can install KAIN as a PWA and talk to your PC's brain.
Protected by a PIN header (X-Kain-Pin).
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import sys
import urllib.parse
import urllib.request
from pathlib import Path

from aiohttp import web

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from overlay_app import OverlayController

MOBILE_UI = ROOT / "mobile_ui"
MOBILE_PIN = os.environ.get("KAIN_MOBILE_PIN") or str(secrets.randbelow(900000) + 100000)
_CHAT_HISTORY: list[dict] = []


def _load_openrouter_key() -> str:
    for env_path in [ROOT / ".env", Path(r"d:\KAIN CORP\MyAI\.env")]:
        if env_path.exists():
            for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = raw.strip()
                if line.startswith("OPENROUTER_API_KEY="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return os.environ.get("OPENROUTER_API_KEY", "")


def _smart_chat_reply(text: str) -> str:
    """Use OpenRouter smart LLM (with DuckDuckGo fallback) instead of raw small checkpoint."""
    api_key = _load_openrouter_key()
    if api_key:
        msgs = [
            {
                "role": "system",
                "content": "You are KAIN, a calm, sharp, helpful AI assistant. Always address the user as Boss (never Sir). Give clear, accurate, concise answers.",
            },
            *_CHAT_HISTORY[-10:],
            {"role": "user", "content": text},
        ]
        for model in [
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "google/gemma-4-31b-it:free",
            "recursive/flint-v1.0:free",
        ]:
            try:
                payload = json.dumps({"model": model, "messages": msgs, "max_tokens": 600}).encode()
                req = urllib.request.Request(
                    "https://openrouter.ai/api/v1/chat/completions",
                    data=payload,
                    method="POST",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=25) as r:
                    data = json.loads(r.read())
                reply = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                reply = reply.strip()
                if reply:
                    _CHAT_HISTORY.extend([{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
                    return reply
            except Exception:
                continue

    # Offline/API fallback: DuckDuckGo Instant Answer
    try:
        url = f"https://api.duckduckgo.com/?q={urllib.parse.quote_plus(text)}&format=json&no_html=1&skip_disambig=1"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            d = json.loads(r.read().decode("utf-8", errors="replace"))
        if d.get("AbstractText"):
            return d["AbstractText"]
    except Exception:
        pass
    return "I'm online and ready, Boss. How can I help?"


def _lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def create_app(load_brain: bool = True) -> web.Application:
    ctrl = OverlayController(load_brain=load_brain)
    app = web.Application()

    async def index(request: web.Request) -> web.Response:
        return web.FileResponse(MOBILE_UI / "index.html")

    async def manifest(request: web.Request) -> web.Response:
        return web.FileResponse(MOBILE_UI / "manifest.json")

    async def sw(request: web.Request) -> web.Response:
        return web.FileResponse(MOBILE_UI / "sw.js", headers={"Content-Type": "application/javascript"})

    async def icon(request: web.Request) -> web.Response:
        svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="16" fill="#0F0E0C"/><circle cx="32" cy="32" r="18" fill="none" stroke="#F5B942" stroke-width="4"/></svg>'
        return web.Response(text=svg, content_type="image/svg+xml")

    async def handle_prompt(request: web.Request) -> web.Response:
        pin = request.headers.get("X-Kain-Pin", "")
        if pin != MOBILE_PIN:
            return web.json_response({"error": "Invalid PIN"}, status=401)
        data = await request.json()
        text = str(data.get("text", "")).strip()
        if not text:
            return web.json_response({"error": "Empty prompt"}, status=400)
        loop = asyncio.get_running_loop()
        low = text.lower()
        is_cmd = (
            low == "train" or low.startswith("train ") or low in {"stop training", "stop train"}
            or "system status" in low or low.startswith("open ")
            or "volume" in low or "brightness" in low
            or "recognize " in low or "enroll " in low or "record " in low or "take photo" in low
        )
        if is_cmd:
            res = await loop.run_in_executor(None, ctrl.handle_prompt, text, "")
        else:
            reply = await loop.run_in_executor(None, _smart_chat_reply, text)
            res = {"ok": True, "reply": reply}
        return web.json_response(res)

    app.router.add_get("/", index)
    app.router.add_get("/manifest.json", manifest)
    app.router.add_get("/sw.js", sw)
    app.router.add_get("/icon.svg", icon)
    app.router.add_post("/api/prompt", handle_prompt)
    return app


def main() -> None:
    port = int(os.environ.get("KAIN_MOBILE_PORT", "8766"))
    ip = _lan_ip()
    print(f"\n[KAIN Mobile Companion]")
    print(f"  Phone URL : http://{ip}:{port}")
    print(f"  Access PIN: {MOBILE_PIN}\n")
    web.run_app(create_app(load_brain=True), host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
