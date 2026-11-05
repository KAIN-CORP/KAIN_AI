#!/usr/bin/env python3
"""
data_feeder.py - Interactive GUI Data Feeder for KAIN (AutonomousBrain)

This GUI application fulfills Teaching Method 2 (Bulk Learning):
  - Opens a desktop window saying "Put the data to feed"
  - Supports dragging in files (text, PDFs, images with OCR, audio with Whisper) or pasting website links
  - Cleans and extracts raw text into training-ready data
  - Feeds the text to the brain (core.py) and displays real-time loss, progress, and generated samples
  - Automatically saves checkpoints to kain_checkpoint.pt
"""

from __future__ import annotations

import math
import os
import sys
import time
import queue
import threading
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure current directory is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

_configured_checkpoint = Path(os.getenv("BRAIN_CHECKPOINT", "kain_checkpoint.pt")).expanduser()
CHECKPOINT_PATH = str((_configured_checkpoint if _configured_checkpoint.is_absolute()
                       else ROOT / _configured_checkpoint).resolve())

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

# Optional Drag-and-Drop library
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False

# Core Brain imports
from core import AutonomousBrain
from network import PRESETS, BrainConfig
from memory import TrainConfig
from training_lock import CheckpointLock

# Multimodal and parsing utilities
try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    import httpx
    from bs4 import BeautifulSoup
    HAS_WEB = True
except ImportError:
    HAS_WEB = False

try:
    from PIL import Image
    import pytesseract
    # Configure default Tesseract path if on Windows
    default_tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    if os.path.exists(default_tess):
        pytesseract.pytesseract.tesseract_cmd = default_tess
    HAS_OCR = True
except ImportError:
    HAS_OCR = False

try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False


# ====================================================================== #
# Data Cleaning & Extraction Helpers
# ====================================================================== #

def clean_extracted_text(text: str) -> str:
    """Normalize whitespace and remove non-printable characters."""
    if not text:
        return ""
    # Normalize unicode to NFKC
    normalized = unicodedata.normalize("NFKC", text)
    # Remove null bytes and obscure control chars while keeping newlines/tabs
    cleaned = "".join(ch for ch in normalized if ch == "\n" or ch == "\t" or unicodedata.category(ch)[0] != "C")
    # Collapse 3+ newlines to double newline
    lines = [line.strip() for line in cleaned.splitlines()]
    result = "\n".join(lines)
    while "\n\n\n" in result:
        result = result.replace("\n\n\n", "\n\n")
    return result.strip()


def extract_text_from_file(file_path: str, log_fn=None) -> Tuple[str, str]:
    """
    Extract readable text from a file based on its extension.
    Returns (cleaned_text, data_type).
    """
    ext = os.path.splitext(file_path)[1].lower()
    
    # 1. Plain text and code files
    if ext in (".txt", ".md", ".py", ".json", ".csv", ".html", ".htm", ".log", ".rst", ".yaml", ".yml"):
        if log_fn:
            log_fn(f"Reading text file: {os.path.basename(file_path)}")
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        return clean_extracted_text(raw), "Text/Code"

    # 2. PDF documents
    if ext == ".pdf":
        if not HAS_PYPDF:
            raise RuntimeError("pypdf is not installed. Run 'pip install pypdf' to extract PDFs.")
        if log_fn:
            log_fn(f"Extracting PDF pages: {os.path.basename(file_path)}...")
        reader = pypdf.PdfReader(file_path)
        extracted = []
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                extracted.append(page_text)
        return clean_extracted_text("\n\n".join(extracted)), "PDF"

    # 3. Images (OCR with Tesseract)
    if ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"):
        if not HAS_OCR:
            raise RuntimeError("Pillow or pytesseract is not installed.")
        if log_fn:
            log_fn(f"Running OCR on image: {os.path.basename(file_path)}...")
        img = Image.open(file_path)
        raw = pytesseract.image_to_string(img)
        return clean_extracted_text(raw), "Image OCR"

    # 4. Audio files (Speech to Text with Whisper)
    if ext in (".mp3", ".wav", ".m4a", ".ogg", ".flac"):
        if not HAS_WHISPER:
            raise RuntimeError("openai-whisper is not installed.")
        if log_fn:
            log_fn(f"Transcribing audio with Whisper (tiny model): {os.path.basename(file_path)}...")
        model = whisper.load_model("tiny")
        res = model.transcribe(file_path)
        return clean_extracted_text(res.get("text", "")), "Audio Whisper"

    # Fallback attempt as text
    if log_fn:
        log_fn(f"Attempting generic text read for: {os.path.basename(file_path)}")
    try:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        return clean_extracted_text(raw), "Generic"
    except Exception as exc:
        raise ValueError(f"Unsupported file format: {ext} ({exc})")


def extract_text_from_url(url: str, log_fn=None) -> Tuple[str, str]:
    """Fetch a web page and strip HTML tags to extract clean body text."""
    if not HAS_WEB:
        raise RuntimeError("httpx and beautifulsoup4 are required for web extraction.")
    if log_fn:
        log_fn(f"Fetching website: {url}...")
    headers = {"User-Agent": "KAIN-DataFeeder/1.0 (Educational AI Learner)"}
    with httpx.Client(timeout=15.0, follow_redirects=True, headers=headers) as client:
        resp = client.get(url)
        resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # Remove script, style, navigation, and header/footer elements
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg", "button"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    return clean_extracted_text(text), "Web Page"


# ====================================================================== #
# Main GUI Window
# ====================================================================== #

class DataFeederApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("KAIN — Data Feeder (Bulk Learning)")
        self.root.geometry("980x740")
        self.root.minsize(800, 600)

        # Brain and training state
        self.brain: Optional[AutonomousBrain] = None
        # Use the project checkpoint regardless of the launcher's working directory.
        self.checkpoint_path = tk.StringVar(value=CHECKPOINT_PATH)
        self.preset_var = tk.StringVar(value="small")
        self.epochs_var = tk.IntVar(value=2)
        
        self.training_thread: Optional[threading.Thread] = None
        self.stop_requested = threading.Event()
        self.msg_queue: queue.Queue = queue.Queue()
        
        # Training queue: list of dicts {"source": str, "type": str, "text": str, "status": str}
        self.queue_items: List[Dict[str, Any]] = []

        self._apply_styles()
        self._build_ui()
        self._start_queue_listener()

        # Welcome message in log
        self._log("Ready. Drop files into the dropzone, paste a URL, or click 'Browse Files'.")
        if HAS_DND:
            self._log("Native Drag-and-Drop is active.")
        else:
            self._log("Drag-and-Drop library not found; file browsing is enabled.")

    def _apply_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        
        # Color palette
        self.c_bg = "#1e1e2e"
        self.c_card = "#252538"
        self.c_border = "#3a3a54"
        self.c_accent = "#89b4fa"
        self.c_green = "#a6e3a1"
        self.c_text = "#cdd6f4"
        self.c_muted = "#a6adc8"
        
        self.root.configure(bg=self.c_bg)
        
        style.configure("TFrame", background=self.c_bg)
        style.configure("Card.TFrame", background=self.c_card, relief="flat")
        style.configure("TLabel", background=self.c_bg, foreground=self.c_text, font=("Segoe UI", 10))
        style.configure("Card.TLabel", background=self.c_card, foreground=self.c_text, font=("Segoe UI", 10))
        style.configure("Header.TLabel", background=self.c_bg, foreground=self.c_accent, font=("Segoe UI", 16, "bold"))
        style.configure("SubHeader.TLabel", background=self.c_bg, foreground=self.c_muted, font=("Segoe UI", 10))
        style.configure("StatValue.TLabel", background=self.c_card, foreground=self.c_green, font=("Segoe UI", 14, "bold"))
        style.configure("StatLabel.TLabel", background=self.c_card, foreground=self.c_muted, font=("Segoe UI", 9))

    def _build_ui(self):
        # Top Header
        top_frame = ttk.Frame(self.root, padding="16 12 16 8")
        top_frame.pack(fill="x")
        
        title_label = ttk.Label(top_frame, text="Put the data to feed", style="Header.TLabel")
        title_label.pack(anchor="w")
        
        subtitle = ttk.Label(
            top_frame,
            text="Drag and drop files (Text, PDFs, Images, Audio) or paste links to train your brain.",
            style="SubHeader.TLabel",
        )
        subtitle.pack(anchor="w")

        # Main Split Container (Left: Feed Input, Right: Live Stats & Training)
        paned = ttk.PanedWindow(self.root, orient="horizontal")
        paned.pack(fill="both", expand=True, padx=16, pady=8)

        left_frame = ttk.Frame(paned, padding=4)
        right_frame = ttk.Frame(paned, padding=4)
        paned.add(left_frame, weight=3)
        paned.add(right_frame, weight=2)

        # ----------------- LEFT SIDE: DATA INTAKE ----------------- #
        # Dropzone Box
        self.dropzone = tk.Label(
            left_frame,
            text="📁 DRAG & DROP FILES HERE\n(Text, PDF, Images, Audio)\n\nor click 'Browse Files'",
            bg=self.c_card,
            fg=self.c_accent,
            font=("Segoe UI", 11, "bold"),
            relief="groove",
            bd=2,
            padx=20,
            pady=30,
            cursor="hand2",
        )
        self.dropzone.pack(fill="x", pady=6)
        self.dropzone.bind("<Button-1>", lambda e: self._browse_files())

        if HAS_DND:
            self.dropzone.drop_target_register(DND_FILES)
            self.dropzone.dnd_bind("<<Drop>>", self._on_drop)

        # Button Bar for browsing
        btn_bar = ttk.Frame(left_frame)
        btn_bar.pack(fill="x", pady=4)
        
        ttk.Button(btn_bar, text="📂 Browse Files", command=self._browse_files).pack(side="left", padx=4)
        ttk.Button(btn_bar, text="📁 Browse Folder", command=self._browse_folder).pack(side="left", padx=4)
        ttk.Button(btn_bar, text="🗑 Clear Queue", command=self._clear_queue).pack(side="right", padx=4)

        # URL Ingestion Bar
        url_frame = ttk.Frame(left_frame)
        url_frame.pack(fill="x", pady=6)
        
        ttk.Label(url_frame, text="URL:").pack(side="left", padx=4)
        self.url_entry = ttk.Entry(url_frame)
        self.url_entry.pack(side="left", fill="x", expand=True, padx=4)
        self.url_entry.insert(0, "https://")
        ttk.Button(url_frame, text="🌐 Fetch Link", command=self._fetch_url).pack(side="left", padx=4)

        # Raw Text Ingestion Bar
        paste_frame = ttk.Frame(left_frame)
        paste_frame.pack(fill="x", pady=4)
        self.paste_entry = ttk.Entry(paste_frame)
        self.paste_entry.pack(side="left", fill="x", expand=True, padx=4)
        self.paste_entry.insert(0, "Or type/paste quick text here...")
        ttk.Button(paste_frame, text="✍ Add Text", command=self._add_direct_text).pack(side="left", padx=4)

        # Queue List Table
        queue_label = ttk.Label(left_frame, text="Intake Queue:", font=("Segoe UI", 10, "bold"))
        queue_label.pack(anchor="w", pady=(8, 2))

        cols = ("source", "type", "chars", "status")
        self.tree = ttk.Treeview(left_frame, columns=cols, show="headings", height=8)
        self.tree.heading("source", text="Source")
        self.tree.heading("type", text="Type")
        self.tree.heading("chars", text="Characters")
        self.tree.heading("status", text="Status")
        self.tree.column("source", width=220)
        self.tree.column("type", width=90)
        self.tree.column("chars", width=80)
        self.tree.column("status", width=90)
        self.tree.pack(fill="both", expand=True, pady=4)

        # ----------------- RIGHT SIDE: BRAIN & STATS ----------------- #
        # Configuration Card
        cfg_card = ttk.Frame(right_frame, style="Card.TFrame", padding=12)
        cfg_card.pack(fill="x", pady=4)

        ttk.Label(cfg_card, text="Brain Settings", style="Card.TLabel", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=2)
        
        row1 = ttk.Frame(cfg_card, style="Card.TFrame")
        row1.pack(fill="x", pady=4)
        ttk.Label(row1, text="Checkpoint:", style="Card.TLabel").pack(side="left", padx=2)
        ttk.Entry(row1, textvariable=self.checkpoint_path, width=20).pack(side="left", fill="x", expand=True, padx=4)

        row2 = ttk.Frame(cfg_card, style="Card.TFrame")
        row2.pack(fill="x", pady=4)
        ttk.Label(row2, text="Model Size:", style="Card.TLabel").pack(side="left", padx=2)
        preset_cb = ttk.Combobox(row2, textvariable=self.preset_var, values=sorted(PRESETS), width=10, state="readonly")
        preset_cb.pack(side="left", padx=4)
        
        ttk.Label(row2, text="Epochs:", style="Card.TLabel").pack(side="left", padx=6)
        ttk.Spinbox(row2, from_=1, to=20, textvariable=self.epochs_var, width=5).pack(side="left", padx=2)

        # Live Stats Dashboard Cards
        stats_frame = ttk.Frame(right_frame, style="Card.TFrame", padding=12)
        stats_frame.pack(fill="x", pady=8)
        
        ttk.Label(stats_frame, text="Live Learning Metrics", style="Card.TLabel", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=2)
        
        stat_grid = ttk.Frame(stats_frame, style="Card.TFrame")
        stat_grid.pack(fill="x", pady=4)

        # Loss Metric
        b1 = ttk.Frame(stat_grid, style="Card.TFrame")
        b1.grid(row=0, column=0, padx=8, pady=4, sticky="w")
        self.lbl_loss = ttk.Label(b1, text="--", style="StatValue.TLabel")
        self.lbl_loss.pack(anchor="w")
        ttk.Label(b1, text="Current Loss", style="StatLabel.TLabel").pack(anchor="w")

        # Tokens Trained Metric
        b2 = ttk.Frame(stat_grid, style="Card.TFrame")
        b2.grid(row=0, column=1, padx=8, pady=4, sticky="w")
        self.lbl_tokens = ttk.Label(b2, text="0", style="StatValue.TLabel")
        self.lbl_tokens.pack(anchor="w")
        ttk.Label(b2, text="Tokens Trained", style="StatLabel.TLabel").pack(anchor="w")

        # Speed Metric
        b3 = ttk.Frame(stat_grid, style="Card.TFrame")
        b3.grid(row=1, column=0, padx=8, pady=4, sticky="w")
        self.lbl_speed = ttk.Label(b3, text="0.0 tok/s", style="StatValue.TLabel")
        self.lbl_speed.pack(anchor="w")
        ttk.Label(b3, text="Speed", style="StatLabel.TLabel").pack(anchor="w")

        # Vocab Size Metric
        b4 = ttk.Frame(stat_grid, style="Card.TFrame")
        b4.grid(row=1, column=1, padx=8, pady=4, sticky="w")
        self.lbl_vocab = ttk.Label(b4, text="259", style="StatValue.TLabel")
        self.lbl_vocab.pack(anchor="w")
        ttk.Label(b4, text="Vocabulary Size", style="StatLabel.TLabel").pack(anchor="w")

        # Action Button
        self.btn_train = tk.Button(
            right_frame,
            text="🚀 START FEEDING BRAIN",
            bg=self.c_green,
            fg="#11111b",
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            pady=10,
            command=self._toggle_training,
        )
        self.btn_train.pack(fill="x", pady=8)

        # Live Log and Sample Console
        console_frame = ttk.Frame(right_frame, style="Card.TFrame", padding=8)
        console_frame.pack(fill="both", expand=True, pady=4)
        
        ttk.Label(console_frame, text="Activity & Generated Thoughts:", style="Card.TLabel", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        
        self.log_text = tk.Text(
            console_frame,
            bg="#181825",
            fg="#cdd6f4",
            insertbackground="#cdd6f4",
            font=("Consolas", 9),
            height=10,
            wrap="word",
        )
        self.log_text.pack(fill="both", expand=True, pady=4)

    # ------------------------------------------------------------------ #
    # Queue Management & File Intake
    # ------------------------------------------------------------------ #

    def _on_drop(self, event):
        raw_paths = event.data
        # tkinterdnd2 provides space-separated paths, with braced paths for spaces: {C:/path with space}
        paths = self.root.tk.splitlist(raw_paths)
        for p in paths:
            self._enqueue_path(p)

    def _browse_files(self):
        chosen = filedialog.askopenfilenames(
            title="Select Files to Feed",
            filetypes=[
                ("All Supported Files", "*.txt;*.md;*.py;*.pdf;*.png;*.jpg;*.jpeg;*.mp3;*.wav;*.json"),
                ("Text & Code", "*.txt;*.md;*.py;*.json;*.csv;*.html"),
                ("PDF Documents", "*.pdf"),
                ("Images (OCR)", "*.png;*.jpg;*.jpeg;*.bmp;*.webp"),
                ("Audio (Whisper)", "*.mp3;*.wav;*.m4a;*.ogg"),
                ("All Files", "*.*"),
            ],
        )
        for p in chosen:
            self._enqueue_path(p)

    def _browse_folder(self):
        folder = filedialog.askdirectory(title="Select Folder to Feed")
        if folder:
            for root_dir, _, files in os.walk(folder):
                for f in files:
                    self._enqueue_path(os.path.join(root_dir, f))

    def _fetch_url(self):
        url = self.url_entry.get().strip()
        if not url or url == "https://":
            messagebox.showwarning("Invalid URL", "Please enter a valid website URL.")
            return

        def task():
            try:
                self._log(f"Fetching {url}...")
                text, kind = extract_text_from_url(url, log_fn=self._log)
                if not text:
                    self._log(f"Warning: No readable text found at {url}")
                    return
                self.msg_queue.put(("ADD_ITEM", {
                    "source": url,
                    "type": kind,
                    "text": text,
                    "chars": len(text),
                    "status": "Ready",
                }))
            except Exception as exc:
                self._log(f"Failed to fetch URL: {exc}")

        threading.Thread(target=task, daemon=True).start()

    def _add_direct_text(self):
        text = self.paste_entry.get().strip()
        if not text or text == "Or type/paste quick text here...":
            return
        cleaned = clean_extracted_text(text)
        self._add_to_queue("Direct Input", "Text", cleaned)
        self.paste_entry.delete(0, tk.END)

    def _enqueue_path(self, path: str):
        if not os.path.exists(path):
            return
        if os.path.isdir(path):
            return

        def task():
            try:
                text, kind = extract_text_from_file(path, log_fn=self._log)
                if not text:
                    self._log(f"Skipped {os.path.basename(path)} (no text extracted).")
                    return
                self.msg_queue.put(("ADD_ITEM", {
                    "source": os.path.basename(path),
                    "full_path": path,
                    "type": kind,
                    "text": text,
                    "chars": len(text),
                    "status": "Ready",
                }))
            except Exception as exc:
                self._log(f"Error reading {os.path.basename(path)}: {exc}")

        threading.Thread(target=task, daemon=True).start()

    def _add_to_queue(self, source: str, kind: str, text: str):
        item = {
            "source": source,
            "type": kind,
            "text": text,
            "chars": len(text),
            "status": "Ready",
        }
        self.queue_items.append(item)
        idx = len(self.queue_items) - 1
        self.tree.insert("", "end", iid=str(idx), values=(source, kind, len(text), "Ready"))

    def _clear_queue(self):
        if self.training_thread and self.training_thread.is_alive():
            messagebox.showinfo("Busy", "Cannot clear queue while training is active.")
            return
        self.queue_items.clear()
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._log("Queue cleared.")

    # ------------------------------------------------------------------ #
    # Training Execution Loop
    # ------------------------------------------------------------------ #

    def _toggle_training(self):
        if self.training_thread and self.training_thread.is_alive():
            # Stop training requested
            self.stop_requested.set()
            self._log("Stopping after current batch completes...")
            self.btn_train.config(text="Stopping...", state="disabled")
            return

        # Start training
        if not self.queue_items:
            messagebox.showinfo("Empty Queue", "Please drop files or add URLs to feed before starting.")
            return

        self.stop_requested.clear()
        self.btn_train.config(text="⏹ STOP FEEDING", bg="#f38ba8")
        self.training_thread = threading.Thread(target=self._run_training_worker, daemon=True)
        self.training_thread.start()

    def _get_or_load_brain(self) -> AutonomousBrain:
        ckpt = self.checkpoint_path.get().strip()
        if os.path.exists(ckpt):
            self._log(f"Resuming existing brain checkpoint: {ckpt}")
            return AutonomousBrain.from_checkpoint(ckpt)
        else:
            preset = self.preset_var.get()
            self._log(f"Creating empty brain ({preset} preset)...")
            return AutonomousBrain.from_preset(preset)

    def _run_training_worker(self):
        try:
            ckpt_path = self.checkpoint_path.get().strip()
            with CheckpointLock(ckpt_path):
                # Reload after acquiring the lock in case another teacher used
                # this checkpoint since the Data Feeder last trained.
                self.brain = self._get_or_load_brain()
                self._run_queued_items(ckpt_path)
        except Exception as exc:
            self._log(f"❌ Training error: {exc}")
        finally:
            self.msg_queue.put(("TRAINING_STOPPED", None))

    def _run_queued_items(self, ckpt_path: str):
        epochs = max(1, self.epochs_var.get())

        for idx, item in enumerate(self.queue_items):
            if self.stop_requested.is_set():
                break
            if item["status"] == "Done":
                continue

            # Update status to Training
            item["status"] = "Training"
            self.msg_queue.put(("UPDATE_ITEM_STATUS", (idx, "Training")))
            self._log(f"\n--- Feeding [{item['type']}]: {item['source']} ---")

            # Feed text into AutonomousBrain
            domain = f"data_feeder:{item['type'].lower()}"
            report = self.brain.feed_text(
                item["text"],
                epochs=epochs,
                domain=domain,
            )

            if report.steps < 1:
                item["status"] = "No update"
                self.msg_queue.put(("UPDATE_ITEM_STATUS", (idx, "No update")))
                self._log(
                    f"⚠ No successful optimizer update for {item['source']}; "
                    "the item was not marked done and the checkpoint was not saved."
                )
                continue

            # Collect metrics
            last_loss = report.last_loss
            speed = report.tokens_per_sec
            tokens_seen = self.brain.tokens_seen
            vocab_sz = self.brain.tokenizer.vocab_size

            self.msg_queue.put(("UPDATE_STATS", {
                "loss": f"{last_loss:.4f}" if not math.isnan(last_loss) else "--",
                "tokens": f"{tokens_seen:,}",
                "speed": f"{speed:.1f} tok/s",
                "vocab": str(vocab_sz),
            }))

            self._log(f"✓ Finished {item['source']}. Loss: {last_loss:.4f} | Tokens trained: {report.tokens_trained}")
            if report.mean_metabolic_cost is not None:
                self._log(f"Novelty-memory residual (diagnostic only): {report.mean_metabolic_cost:.4f}")

            # Sample the Brain periodically; this is not an assessment.
            sample_prompt = "The "
            generated = self.brain.generate(prompt=sample_prompt, max_new_tokens=25, temperature=0.7)
            self._log(f"Brain thought sample: \"{sample_prompt}{generated}\"")

            # Save checkpoint
            self.brain.save_checkpoint(ckpt_path)
            self._log(f"Checkpoint saved to {ckpt_path}")

            item["status"] = "Done"
            self.msg_queue.put(("UPDATE_ITEM_STATUS", (idx, "Done")))

        self._log("\n🎉 Feeding loop completed.")

    # ------------------------------------------------------------------ #
    # Message Dispatcher & Logging
    # ------------------------------------------------------------------ #

    def _start_queue_listener(self):
        def check():
            while not self.msg_queue.empty():
                msg_type, data = self.msg_queue.get_nowait()
                if msg_type == "ADD_ITEM":
                    self.queue_items.append(data)
                    idx = len(self.queue_items) - 1
                    self.tree.insert("", "end", iid=str(idx), values=(
                        data["source"], data["type"], data["chars"], data["status"]
                    ))
                elif msg_type == "UPDATE_ITEM_STATUS":
                    idx, status = data
                    self.tree.set(str(idx), column="status", value=status)
                elif msg_type == "UPDATE_STATS":
                    self.lbl_loss.config(text=data["loss"])
                    self.lbl_tokens.config(text=data["tokens"])
                    self.lbl_speed.config(text=data["speed"])
                    self.lbl_vocab.config(text=data["vocab"])
                elif msg_type == "TRAINING_STOPPED":
                    self.btn_train.config(text="🚀 START FEEDING BRAIN", bg=self.c_green, state="normal")
            self.root.after(100, check)

        self.root.after(100, check)

    def _log(self, text: str):
        def append():
            self.log_text.insert("end", text + "\n")
            self.log_text.see("end")
        self.root.after(0, append)


# ====================================================================== #
# Entry Point
# ====================================================================== #

def main():
    if HAS_DND:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    app = DataFeederApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
