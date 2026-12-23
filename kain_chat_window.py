"""
KAIN AI — Native Desktop Chat Window
===================================
Standalone Windows desktop chat window (tkinter) for chatting directly
with your local KAIN neural models (100M+ Master, 5.5M Instruct, or 13.9M Foundation).
"""

from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import scrolledtext, ttk, filedialog, messagebox

ROOT = Path(__file__).resolve().parent
VENV_LIB_BIN = ROOT / "venv" / "Library" / "bin"
if VENV_LIB_BIN.exists():
    os.environ["PATH"] = str(VENV_LIB_BIN) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(VENV_LIB_BIN))

sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from core import AutonomousBrain
from kain_chat_assistant import KainKnowledgeIndex, looks_garbled, try_solve_math
from network import BrainConfig, BrainNetwork
from state_manager import detect_best_device
from tokenizer import DynamicTokenizer
from desktop_skills import Skills, HELP, STOP
from desktop_router import running
from word_tools import transform


class KainChatBackend:
    """Loads and runs KAIN models locally on Intel Arc XPU / CPU."""

    def __init__(self) -> None:
        self.device, self.device_desc = detect_best_device()
        self.lock = threading.Lock()
        self.active_name = ""
        self.model = None
        self.tokenizer = None
        self.knowledge = KainKnowledgeIndex()
        self.skills = Skills(ROOT)
        self.history: list[tuple[str, str]] = []
        self.smart_mode: bool = True

    def clear_history(self) -> None:
        with self.lock:
            self.history.clear()

    def load_model(self, choice: str) -> str:
        with self.lock:
            if choice == "Foundation 13.9M (Constitutional)":
                tok_path = ROOT / "foundation_programme" / "data" / "tokenizer.json"
                ckpt_path = ROOT / "foundation_programme" / "checkpoints" / "ckpt_constitutional.pt"
                tok = DynamicTokenizer.from_state(json.loads(tok_path.read_text(encoding="utf-8")))
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                cfg = BrainConfig.from_dict(ckpt["config"])
                m = BrainNetwork(cfg).to(self.device)
                m.load_state_dict(ckpt["model"])
                self.model, self.tokenizer = m, tok
            elif choice == "KAIN 5.5M (Instant Instruct)":
                brain = AutonomousBrain.from_checkpoint(str(ROOT / "kain_instruct_checkpoint.pt"))
                self.model = brain.model.to(self.device)
                self.tokenizer = brain.tokenizer
            else:
                brain = AutonomousBrain.from_checkpoint(str(ROOT / "kain_100m_checkpoint.pt"))
                self.model = brain.model.to(self.device)
                self.tokenizer = brain.tokenizer

            self.model.eval()
            self.active_name = choice
            params_m = sum(p.numel() for p in self.model.parameters()) / 1e6
            return f"Loaded {choice} ({params_m:.2f}M params) on {self.device_desc}"

    @torch.no_grad()
    def _generate_neural(self, prompt: str, max_tokens: int = 200) -> str:
        if self.model is None or self.tokenizer is None:
            return "Model is still loading..."
        tok = self.tokenizer
        # Include recent turns if available, keeping prompt clean
        if self.history:
            ctx_lines = []
            for u, a in self.history[-3:]:
                ctx_lines.append(f"User: {u}\nKAIN: {a}")
            ctx_lines.append(f"User: {prompt.strip()}\nKAIN: ")
            fmt = "\n".join(ctx_lines)
        else:
            fmt = f"User: {prompt.strip()}\nKAIN: "

        ids = tok.encode(fmt)
        ctx = getattr(self.model.config, "block_size", 512)
        if len(ids) > ctx - 32:
            fmt = f"User: {prompt.strip()}\nKAIN: "
            ids = tok.encode(fmt)

        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        gen = []
        for _ in range(max_tokens):
            logits, _ = self.model(inp[:, -ctx:])
            next_logits = logits[0, -1, :].clone()
            for t in set(inp[0, -10:].tolist()):
                next_logits[t] -= 1.0
            probs = F.softmax(next_logits / 0.15, dim=-1)
            v, idxs = torch.topk(probs, min(12, probs.size(-1)))
            nxt = idxs[torch.multinomial(v / v.sum(), 1)].view(1, 1)
            inp = torch.cat([inp, nxt], dim=1)
            if nxt.item() == tok.eos_id:
                break
            gen.append(nxt.item())
        out = tok.decode(gen).strip()
        if "User:" in out:
            out = out.split("User:")[0].strip()
        return out or "(empty output)"

    def reply(self, prompt: str, max_tokens: int = 200) -> str:
        clean = prompt.strip()
        with self.lock:
            if not running(ROOT):
                return STOP
            if self.smart_mode or clean.startswith("/"):
                result = self.skills.handle(clean, self)
                if result is not None:
                    return result
            if not self.smart_mode:
                ans = self._generate_neural(clean, max_tokens=max_tokens)
                self.history.append((clean, ans))
                return ans

            # Smart Chat: 1) Exact Math Solver, 2) Verified Local Knowledge, 3) 101.9M Neural Model
            math_ans = transform(clean) or try_solve_math(clean)
            if math_ans is not None:
                self.history.append((clean, math_ans))
                return math_ans

            kb_hit = self.knowledge.search(clean, min_score=0.55)
            if kb_hit is not None:
                _score, item = kb_hit
                ans = item["response"]
                self.history.append((clean, ans))
                return ans

            ans = self._generate_neural(clean, max_tokens=max_tokens)
            if looks_garbled(ans):
                kb_fallback = self.knowledge.search(clean, min_score=0.38)
                if kb_fallback is not None:
                    ans = kb_fallback[1]["response"]
                else:
                    ans = "I am not completely sure about that yet. You can teach me right here by typing: /teach your question | the answer"
            self.history.append((clean, ans))
            return ans


class KainChatWindow:
    """Tkinter desktop chat window for KAIN AI."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("KAIN AI — Local Neural Chat Window")
        self.root.geometry("820x640")
        self.root.configure(bg="#0f1117")
        self.backend = KainChatBackend()

        # Top bar: title + model selector
        top = tk.Frame(root, bg="#171a24", pady=10, padx=14)
        top.pack(fill=tk.X)

        tk.Label(top, text="KAIN AI", font=("Segoe UI", 14, "bold"), fg="#f5b942", bg="#171a24").pack(side=tk.LEFT)
        self.status_var = tk.StringVar(value="Loading model...")
        tk.Label(top, textvariable=self.status_var, font=("Segoe UI", 9), fg="#9aa4bf", bg="#171a24").pack(side=tk.LEFT, padx=14)

        self.model_var = tk.StringVar(value="KAIN 100M+ (Master)")
        self.selector = ttk.Combobox(
            top,
            textvariable=self.model_var,
            state="readonly",
            width=30,
            values=[
                "KAIN 100M+ (Master)",
                "KAIN 5.5M (Instant Instruct)",
                "Foundation 13.9M (Constitutional)",
            ],
        )
        self.selector.pack(side=tk.RIGHT)
        self.selector.bind("<<ComboboxSelected>>", lambda _e: self._load_async(self.model_var.get()))

        self.smart_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            top,
            text="Smart Chat",
            variable=self.smart_var,
            command=self._toggle_smart,
            font=("Segoe UI", 9),
            fg="#cfd6e6",
            bg="#171a24",
            selectcolor="#1c202c",
            activebackground="#171a24",
            activeforeground="#f5b942",
        ).pack(side=tk.RIGHT, padx=(0, 12))

        bar = ttk.Frame(root)
        bar.pack(fill=tk.X)
        for title, action in [
            ("Skills", lambda: self._append("sys", HELP + "\n")),
            ("Open Image", self.open_image),
            ("Suggest", lambda: self.prefill("/suggest ")),
            ("Write", lambda: self.prefill("/write ")),
            ("Python", lambda: self.prefill("/code ")),
            ("Recipe", lambda: self.prefill("/cook ")),
            ("Voice file", lambda: self.prefill("/speak ")),
            ("Teach", lambda: self.prefill("/teach ")),
        ]:
            ttk.Button(bar, text=title, command=action).pack(side=tk.LEFT, expand=True, fill=tk.X)
        # Chat transcript
        self.chat_box = scrolledtext.ScrolledText(
            root,
            wrap=tk.WORD,
            font=("Consolas", 10),
            bg="#12141c",
            fg="#e8ecf5",
            insertbackground="#f5b942",
            relief=tk.FLAT,
            padx=14,
            pady=12,
        )
        self.chat_box.pack(fill=tk.BOTH, expand=True, padx=12, pady=(10, 6))
        self.chat_box.tag_config("user", foreground="#60a5fa", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("kain", foreground="#f5b942", font=("Segoe UI", 10, "bold"))
        self.chat_box.tag_config("sys", foreground="#7c859e", font=("Segoe UI", 9, "italic"))
        self.chat_box.configure(state=tk.DISABLED)

        # Bottom input bar
        bottom = tk.Frame(root, bg="#0f1117", padx=12, pady=10)
        bottom.pack(fill=tk.X)

        self.entry = tk.Entry(
            bottom,
            font=("Segoe UI", 11),
            bg="#1c202c",
            fg="#f3f5fa",
            insertbackground="#f5b942",
            relief=tk.FLAT,
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(0, 8))
        self.entry.bind("<Return>", lambda _e: self.on_send())

        self.send_btn = tk.Button(
            bottom,
            text="Send",
            command=self.on_send,
            font=("Segoe UI", 10, "bold"),
            bg="#f5b942",
            fg="#0f1117",
            relief=tk.FLAT,
            padx=18,
            pady=6,
            cursor="hand2",
        )
        self.send_btn.pack(side=tk.LEFT, padx=(0, 6))

        tk.Button(
            bottom,
            text="Clear",
            command=self.on_clear,
            font=("Segoe UI", 10),
            bg="#262b3b",
            fg="#cfd6e6",
            relief=tk.FLAT,
            padx=12,
            pady=6,
            cursor="hand2",
        ).pack(side=tk.LEFT)

        self._append("sys", "Initializing KAIN local neural engine...\n")
        self._load_async(self.model_var.get())

    def _append(self, tag: str, text: str) -> None:
        self.chat_box.configure(state=tk.NORMAL)
        self.chat_box.insert(tk.END, text, tag if tag in ("user", "kain", "sys") else "")
        self.chat_box.see(tk.END)
        self.chat_box.configure(state=tk.DISABLED)

    def _load_async(self, choice: str) -> None:
        self.status_var.set(f"Loading {choice}...")
        self.send_btn.configure(state=tk.DISABLED)

        def _worker():
            try:
                msg = self.backend.load_model(choice)
            except Exception as exc:
                msg = f"Model load failed ({type(exc).__name__}). Select another model. Skills remain available."
            self.root.after(0, lambda: self._on_loaded(msg))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_loaded(self, msg: str) -> None:
        self.status_var.set(msg)
        self.send_btn.configure(state=tk.NORMAL)
        self._append("sys", f"{msg}\n\n")
        self.entry.focus_set()

    def _toggle_smart(self) -> None:
        self.backend.smart_mode = bool(self.smart_var.get())
        mode_name = "Smart Chat (Neural + Math + Memory)" if self.backend.smart_mode else "Pure Neural Weights Only"
        self._append("sys", f"Switched mode to: {mode_name}\n\n")

    def on_clear(self) -> None:
        self.backend.clear_history()
        self.backend.skills.image = None
        self.chat_box.configure(state=tk.NORMAL)
        self.chat_box.delete("1.0", tk.END)
        self.chat_box.configure(state=tk.DISABLED)

    def prefill(self, prefix: str) -> None:
        self.entry.insert(0, prefix)
        self.entry.focus_set()

    def open_image(self) -> None:
        if str(self.send_btn["state"]) == "disabled":
            return
        filename = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp")])
        if filename:
            self.run_task(lambda: self.backend.skills.inspect(Path(filename)))

    def on_send(self) -> None:
        if str(self.send_btn["state"]) == "disabled":
            return
        prompt = self.entry.get().strip()
        if not prompt:
            return
        if prompt.lower().split()[0] in ("/label", "/undo") and not messagebox.askyesno(
                "Approve drawing model change", f"Apply {prompt} to the local drawing model?"):
            return
        self.entry.delete(0, tk.END)
        self._append("user", f"You: ")
        self._append("", f"{prompt}\n")
        self.run_task(lambda: self.backend.reply(prompt))

    def run_task(self, task) -> None:
        self.send_btn.configure(state=tk.DISABLED)
        self.selector.configure(state=tk.DISABLED)
        self.status_var.set("KAIN is thinking...")

        def _worker():
            try:
                ans = task()
            except Exception as exc:
                ans = f"Could not complete this request ({type(exc).__name__}). See DESKTOP.md for help."
            self.root.after(0, lambda: self._on_reply(ans))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_reply(self, ans: str) -> None:
        self.selector.configure(state="readonly")
        self._append("kain", "KAIN: ")
        self._append("", f"{ans}\n\n")
        self.status_var.set(f"Ready ({self.backend.active_name})")
        self.send_btn.configure(state=tk.NORMAL)
        self.entry.focus_set()


def main() -> None:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = tk.Tk()
    KainChatWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
