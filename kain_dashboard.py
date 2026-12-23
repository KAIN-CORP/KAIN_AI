"""KAIN dashboard. Serve only the local application and serialize model inference."""
import argparse
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8095"
MODELS = ["KAIN 100M+ (Master)", "KAIN 5.5M (Instant Instruct)", "Foundation 13.9M (Constitutional)"]
ASSETS = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
          "/style.css": ("style.css", "text/css")}
lock = threading.Lock()
backend = None
status = {"app": "KAIN", "state": "loading", "models": MODELS}


def load(choice):
    global backend
    status.update(state="loading")
    try:
        from kain_chat_window import KainChatBackend, torch
        torch.set_num_threads(4)
        brain = KainChatBackend()
        brain.device = torch.device("cpu")
        brain.device_desc = "CPU"
        brain.load_model(choice)
        backend = brain
        status.update(state="ready", model=choice, params=sum(p.numel() for p in brain.model.parameters()))
    except Exception as exc:
        status.update(state="ready" if backend else "error")
        print("Model load failed", type(exc).__name__, flush=True)
        raise


def initialize():
    with lock:
        try:
            load(MODELS[0])
        except Exception:
            pass


def chat(data):
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 1500:
        raise ValueError("Enter a message up to 1,500 characters.")
    prompt = prompt.strip()
    if prompt.startswith("/") and prompt.split()[0].lower() not in (
            "/teach", "/forget", "/write", "/code", "/cook", "/lesson", "/suggest", "/skills"):
        raise ValueError("That command is unavailable here. Open Skills for supported commands.")
    if prompt.lower()=="/skills":
        return {"reply":"Try /code sort, /cook oats, /write Maya | meeting on Friday, /suggest plan lunch, or /lesson followed by an instruction. Use /teach question | answer to save a fact locally and /forget question to remove it."}
    history = data.get("history", [])
    if not isinstance(history, list) or len(history)>3 or any(
            not isinstance(pair,list) or len(pair)!=2 or any(not isinstance(t,str) or len(t)>2000 for t in pair)
            for pair in history):
        raise ValueError("Invalid chat history.")
    backend.smart_mode = data.get("smart",True) is True
    backend.history = [tuple(pair) for pair in history]
    try:
        return {"reply":backend.reply(prompt, max_tokens=100)}
    finally:
        backend.history.clear()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, value, code=200, mime="application/json"):
        body = value if isinstance(value,bytes) else json.dumps(value).encode()
        self.send_response(code)
        self.send_header("Content-Type",mime+"; charset=utf-8")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        return self.headers.get("Host") in ("localhost:8095","127.0.0.1:8095")

    def do_GET(self):
        if not self.local():
            return self.send({},403)
        if self.path in ASSETS:
            name,mime=ASSETS[self.path]
            return self.send((ROOT/"web_chat"/name).read_bytes(),mime=mime)
        if self.path=="/api/status":
            from desktop_router import running
            return self.send(dict(status,stopped=not running(ROOT)))
        self.send({},404)

    def do_POST(self):
        if not self.local() or self.headers.get("Origin")!="http://"+self.headers["Host"] or self.headers.get("X-Kain")!="chat":
            return self.send({},403)
        image=self.path=="/api/image"
        try:
            count=int(self.headers.get("Content-Length","0"))
            if count<=0 or count>(8*1024*1024 if image else 64000):
                return self.send({"error":"Upload a smaller file or message."},413)
            raw=self.rfile.read(count)
            data={} if image else json.loads(raw)
            if not isinstance(data,dict):
                return self.send({},400)
            if not lock.acquire(blocking=False):
                return self.send({"error":"KAIN is busy. Try again in a moment."},409)
            try:
                if self.path=="/api/model" and data.get("model") in MODELS:
                    load(data["model"])
                    return self.send(status)
                if not backend:
                    return self.send({"error":"Choose a model to load first."},503)
                if image:
                    try:
                        reply=backend.skills.inspect(io.BytesIO(raw))
                    finally:
                        backend.skills.image=None
                    return self.send({"reply":reply})
                if self.path=="/api/chat":
                    return self.send(chat(data))
                return self.send({},404)
            finally:
                lock.release()
        except Exception as exc:
            print("Request failed",type(exc).__name__,flush=True)
            reason="Could not read the image. Use PNG, JPEG, BMP or WebP." if image else "Request failed. Try a shorter message or a different model."
            if type(exc) is ValueError and self.path=="/api/chat":
                reason=str(exc) if str(exc).startswith(("Enter a message","That command","Invalid chat")) else reason
            self.send({"error":reason},400)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--open",action="store_true")
    args=parser.parse_args()
    try:
        server=ThreadingHTTPServer(("127.0.0.1",8095), Handler)
    except OSError:
        with urlopen(URL+"/api/status",timeout=5) as response:
            if json.load(response).get("app")!="KAIN":
                raise
        if args.open:
            webbrowser.open(URL)
        return
    print("KAIN dashboard",URL,flush=True)
    threading.Thread(target=initialize,daemon=True).start()
    if args.open:
        threading.Timer(0.5, webbrowser.open,args=(URL,)).start()
    server.serve_forever()


if __name__=="__main__":
    main()
