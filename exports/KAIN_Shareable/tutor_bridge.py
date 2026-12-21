#!/usr/bin/env python3
"""
tutor_bridge.py - Autonomous multimodal "Tutor" for AutonomousBrain (core.py)

Drop this file next to core.py (D:\\KAIN) and run:   python tutor_bridge.py

Pipeline:
  Curriculum (phase per subject) -> DuckDuckGo query -> ContentFilter
  -> Extractors (HTML / Image OCR + optional local shape/color vision / Video->Whisper) -> Lesson Payload
  -> brain.feed_text(payload) -> periodic checkpoint

No API keys needed: web search uses DuckDuckGo (pip install ddgs).
Everything below is OPTIONAL, set in a .env file next to this script:
  SEARCH_DELAY_SECONDS=3        # min gap between searches (avoids DDG rate limits)
  DDG_PROXY=                    # optional, e.g. socks5://127.0.0.1:9150
  SEARCH_REGION=us-en           # DuckDuckGo region (keeps results English)
  REQUIRE_ENGLISH=1             # reject non-English pages before they reach the brain
  PAYLOAD_ASCII_ONLY=0          # 1 = strip all non-ASCII chars (safest for tiny tokenizers)
  RESPECT_ROBOTS=1              # 1 = obey robots.txt (recommended); 0 = ignore
  EXTRA_BLOCKED_DOMAINS=        # comma list, e.g. example.com,foo.org
  LEARNING_DOMAINS=             # comma list of preferred hosts; each must also pass the fixed allowlist
  TESSERACT_CMD=C:\\Program Files\\Tesseract-OCR\\tesseract.exe
  WHISPER_MODEL=base            # tiny | base | small | medium
  LESSONS_PER_PHASE=25          # accepted lessons needed to graduate a phase
  TUTOR_EPOCHS_PER_LESSON=5    # training passes per accepted source lesson
  MASTERY_LEDGER=               # optional path shared with live_assessment.py
  CHECKPOINT_EVERY_LESSONS=10
  CHECKPOINT_EVERY_SECONDS=300
  CHECKPOINT_METHOD=            # force a specific brain method name
  RESUME_BRAIN=0                # 1 = try brain load method on startup
  LESSON_SOURCE=relational       # relational (offline) | web (allowlisted educational sources)
  MAX_LESSON_CHARS=6000
  MAX_VIDEO_SECONDS=1200
  LOOP_DELAY_SECONDS=5
  HITS_PER_CYCLE=3
"""
from __future__ import annotations

import asyncio
import argparse
import hashlib
import inspect
import io
import ipaddress
import json
import math
import os
import random
import re
import sys
import time
import traceback
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

# --------------------------------------------------------------------------- #
# Path + brain import (strictly decoupled, directly wired)
# --------------------------------------------------------------------------- #
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import AutonomousBrain  # noqa: E402
from training_lock import CheckpointBusyError, CheckpointLock  # noqa: E402

import httpx  # noqa: E402
from bs4 import BeautifulSoup  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

try:
    from ddgs import DDGS  # noqa: E402
except ImportError:  # the default relational lesson source works offline
    DDGS = None

try:
    import pytesseract
except ImportError:  # handled at runtime
    pytesseract = None

try:
    from rich.console import Console
    from rich.markup import escape as _esc
    _console = Console()

    def _print(msg: str) -> None:
        _console.print(msg, highlight=False)
except ImportError:  # plain fallback
    def _esc(x: str) -> str:
        return x

    def _print(msg: str) -> None:
        print(re.sub(r"\[/?[a-z ]+\]", "", msg))


def log(tag: str, msg: str, color: str = "white") -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    style = color if color.startswith("bold") else f"bold {color}"
    _print(f"[dim]{ts}[/dim] [{style}]{tag:<10}[/{style}] {_esc(str(msg))}")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    lessons_per_phase: int = 25
    lesson_epochs: int = 5
    ckpt_every_lessons: int = 10
    ckpt_every_seconds: int = 300
    ckpt_method: str = ""
    resume_brain: bool = True
    checkpoint_path: Path = ROOT / "kain_checkpoint.pt"
    search_delay: float = 3.0
    ddg_proxy: str = ""
    search_region: str = "us-en"
    require_english: bool = True
    ascii_only: bool = False
    respect_robots: bool = True
    extra_blocked: str = ""
    learning_domains: str = ("learnenglishkids.britishcouncil.org,readingrockets.org,"
                             "phonics.com,khanacademy.org/kids")
    max_lesson_chars: int = 6000
    max_video_seconds: int = 1200
    loop_delay: float = 5.0
    hits_per_cycle: int = 3
    lesson_source: str = "relational"
    whisper_model: str = "base"
    state_file: Path = ROOT / "tutor_state.json"
    mastery_ledger: Path = ROOT / "mastery_assessments.jsonl"

    def __post_init__(self) -> None:
        if self.lesson_epochs < 1:
            raise ValueError("lesson_epochs must be >= 1")
        if self.lesson_source not in {"relational", "web"}:
            raise ValueError("lesson_source must be 'relational' or 'web'")

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv(ROOT / ".env")
        if pytesseract:
            configured_tesseract = os.getenv("TESSERACT_CMD")
            default_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
            if configured_tesseract:
                pytesseract.pytesseract.tesseract_cmd = configured_tesseract
            elif default_tesseract.exists():
                pytesseract.pytesseract.tesseract_cmd = str(default_tesseract)
        g = os.getenv
        checkpoint_path = Path(g("BRAIN_CHECKPOINT", str(ROOT / "kain_checkpoint.pt"))).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        mastery_ledger = Path(g("MASTERY_LEDGER", str(ROOT / "mastery_assessments.jsonl"))).expanduser()
        if not mastery_ledger.is_absolute():
            mastery_ledger = ROOT / mastery_ledger
        return cls(
            lessons_per_phase=int(g("LESSONS_PER_PHASE", 25)),
            lesson_epochs=int(g("TUTOR_EPOCHS_PER_LESSON", 5)),
            ckpt_every_lessons=int(g("CHECKPOINT_EVERY_LESSONS", 10)),
            ckpt_every_seconds=int(g("CHECKPOINT_EVERY_SECONDS", 300)),
            ckpt_method=g("CHECKPOINT_METHOD", ""),
            resume_brain=g("RESUME_BRAIN", "1") != "0",
            checkpoint_path=checkpoint_path.resolve(),
            search_delay=float(g("SEARCH_DELAY_SECONDS", 3)),
            ddg_proxy=g("DDG_PROXY", ""),
            search_region=g("SEARCH_REGION", "us-en"),
            require_english=g("REQUIRE_ENGLISH", "1") != "0",
            ascii_only=g("PAYLOAD_ASCII_ONLY", "0") == "1",
            respect_robots=g("RESPECT_ROBOTS", "1") != "0",
            extra_blocked=g("EXTRA_BLOCKED_DOMAINS", ""),
            learning_domains=g("LEARNING_DOMAINS",
                                "learnenglishkids.britishcouncil.org,readingrockets.org,"
                                "phonics.com,khanacademy.org/kids"),
            max_lesson_chars=int(g("MAX_LESSON_CHARS", 6000)),
            max_video_seconds=int(g("MAX_VIDEO_SECONDS", 1200)),
            loop_delay=float(g("LOOP_DELAY_SECONDS", 5)),
            hits_per_cycle=int(g("HITS_PER_CYCLE", 3)),
            lesson_source=g("LESSON_SOURCE", "relational").strip().lower(),
            whisper_model=g("WHISPER_MODEL", "base"),
            mastery_ledger=mastery_ledger.resolve(),
        )


UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

ALLOWED_DOMAINS = frozenset({
    "wikipedia.org",
    "wikimedia.org",
    "arxiv.org",
    "docs.python.org",
    "gutenberg.org",
    "britishcouncil.org",
    "readingrockets.org",
    "phonics.com",
    "khanacademy.org",
    "portswigger.net",
    "owasp.org",
    "nist.gov",
})


def is_url_allowed(url: str) -> bool:
    """Allow only HTTP(S) URLs on the tutor's explicit educational-source list."""
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        port = parsed.port
    except (TypeError, ValueError):
        return False
    if (parsed.scheme.lower() not in {"http", "https"} or not host
            or parsed.username is not None or parsed.password is not None):
        return False
    if port is not None and port != (443 if parsed.scheme.lower() == "https" else 80):
        return False
    return any(host == domain or host.endswith("." + domain) for domain in ALLOWED_DOMAINS)


def safe_redirect_url(current_url: str, location: str) -> str:
    """Resolve and validate a redirect before the next network request is made."""
    target = urljoin(current_url, location)
    if not is_url_allowed(target):
        raise RestrictedAccess(f"redirect target is outside the approved source list: {target}")
    return target


# --------------------------------------------------------------------------- #
# 1. DUCKDUCKGO SEARCH & SAFETY GATEWAY  (no API keys)
# --------------------------------------------------------------------------- #
@dataclass
class Hit:
    title: str
    link: str
    snippet: str
    kind: str  # text | image | video


class _Throttle:
    """Serialises searches and enforces a minimum gap (DDG rate-limits bursts)."""

    def __init__(self):
        self._lock: asyncio.Lock | None = None
        self._loop = None
        self.last = 0.0

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._loop is not loop:  # safe across asyncio.run() calls
            self._lock, self._loop = asyncio.Lock(), loop
        return self._lock

    async def wait(self, interval: float) -> None:
        async with self._get_lock():
            gap = interval - (time.monotonic() - self.last)
            if gap > 0:
                await asyncio.sleep(gap)
            self.last = time.monotonic()


_THROTTLE = _Throttle()
_SEARCH_SETTINGS = {"interval": 3.0, "proxy": "", "region": "us-en"}


def _ddg_sync(query: str, kind: str, max_results: int) -> list[dict]:
    """Blocking DDG call (run in a worker thread). Safe-search forced ON."""
    if DDGS is None:
        raise RuntimeError("web lesson source requires the optional ddgs package")
    kw = {"proxy": _SEARCH_SETTINGS["proxy"]} if _SEARCH_SETTINGS["proxy"] else {}
    rg = _SEARCH_SETTINGS["region"]
    with DDGS(timeout=15, **kw) as ddgs:
        if kind == "image":
            raw = ddgs.images(query, region=rg, safesearch="on", max_results=max_results)
        elif kind == "video":
            raw = ddgs.videos(query, region=rg, safesearch="on", max_results=max_results)
        else:
            raw = ddgs.text(query, region=rg, safesearch="on", max_results=max_results)
        raw = list(raw or [])
    out = []
    for r in raw:
        if kind == "image":      # direct image URL, page title, source site
            link, snippet = r.get("image"), r.get("source") or ""
        elif kind == "video":    # 'content' is the video page URL
            link, snippet = r.get("content"), r.get("description") or ""
        else:
            link, snippet = r.get("href"), r.get("body") or ""
        if link:
            out.append({"title": r.get("title") or "", "link": link, "snippet": snippet})
    return out


async def autonomous_search(query: str, max_results: int = 5, *, kind: str = "text",
                            offset: int = 0) -> list[dict]:
    """Queries the web anonymously without API keys.

    Returns [{"title", "link", "snippet"}, ...]. `offset` skips already-used results
    (DDG has no 'start' parameter, so we fetch offset+max_results and slice).
    Rate limits are handled with spacing + retries; on total failure returns [].
    """
    log("SEARCH", f"{kind}: '{query}' (offset {offset}, want {max_results})", "blue")
    want = min(offset + max_results, 100)
    last_err = None
    for attempt in range(3):
        await _THROTTLE.wait(_SEARCH_SETTINGS["interval"])
        try:
            results = await asyncio.to_thread(_ddg_sync, query, kind, want)
            return results[offset:offset + max_results]
        except Exception as e:  # ratelimit / timeout / "No results found"
            last_err = e
            pause = 5 * (3 ** attempt)  # 5s, 15s, 45s
            log("SEARCH", f"attempt {attempt + 1}/3 failed ({type(e).__name__}: {str(e)[:90]}); "
                          f"retry in {pause}s", "yellow")
            if attempt < 2:
                await asyncio.sleep(pause)
    log("SEARCH", f"search failed after retries: {type(last_err).__name__}: {last_err}", "red")
    return []


class DuckDuckGoGateway:
    """Adapter: autonomous_search() -> list[Hit] for the Tutor pipeline."""

    def __init__(self, cfg: Config):
        _SEARCH_SETTINGS["interval"] = cfg.search_delay
        _SEARCH_SETTINGS["proxy"] = cfg.ddg_proxy
        _SEARCH_SETTINGS["region"] = cfg.search_region

    async def search(self, query: str, kind: str, start: int = 1) -> list[Hit]:
        if "site:" in query.lower():
            fenced_query = query
        else:
            site_filter = " OR ".join(f"site:{domain}" for domain in sorted(ALLOWED_DOMAINS))
            fenced_query = f"{query} ({site_filter})"
        rows = await autonomous_search(fenced_query, 10, kind=kind, offset=max(0, start - 1))
        hits = [Hit(title=r["title"], link=r["link"], snippet=r["snippet"], kind=kind) for r in rows]
        hits = [hit for hit in hits if is_url_allowed(hit.link)]
        if kind == "video":
            hits = [h for h in hits if "youtube.com/watch" in h.link or "youtu.be/" in h.link]
        log("SEARCH", f"{kind} -> {len(hits)} usable hits", "blue")
        return hits


class RestrictedAccess(Exception):
    """Site/page/video is access-restricted (login, paywall, forbidden, age-gate...).
    ban_host=False -> skip this page only (used for fuzzy text heuristics)."""

    def __init__(self, msg: str, ban_host: bool = True):
        super().__init__(msg)
        self.ban_host = ban_host


class BrainError(Exception):
    """brain.feed_text keeps failing; continuing would just discard lessons."""


class NoLearningStep(Exception):
    """The Brain accepted a call but performed no optimizer update for its lesson."""


RESTRICTED_STATUS = {401, 402, 403, 407, 429, 451}
RESTRICTED_VIDEO_ERR = re.compile(
    r"sign in|log ?in|private video|members[- ]only|premium|age[- ]restricted|confirm your age|"
    r"not available in your country|geo[- ]?restrict|unavailable|not a bot|copyright|removed|terminated",
    re.I)


class RobotsPolicy:
    """robots.txt compliance, cached per site.
    200 -> parsed rules | 404/410/other 4xx -> allowed | 401/403, 5xx, unreachable -> site skipped."""
    TTL_OK, TTL_FAIL = 86400, 3600

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._cache: dict[str, tuple[float, str, object]] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    @staticmethod
    async def _load(origin: str) -> tuple[str, object]:
        if not is_url_allowed(origin):
            return "deny", "robots.txt origin is outside the approved source list"
        try:
            async with httpx.AsyncClient(headers={"User-Agent": UA}, follow_redirects=False, timeout=8) as c:
                url = origin + "/robots.txt"
                for _ in range(11):
                    r = await c.get(url)
                    if r.status_code not in {301, 302, 303, 307, 308}:
                        break
                    location = r.headers.get("location")
                    if not location:
                        return "deny", "robots.txt redirect had no Location header"
                    url = safe_redirect_url(url, location)
                else:
                    return "deny", "robots.txt exceeded the redirect limit"
        except Exception as e:
            return "deny", f"robots.txt unreachable ({type(e).__name__})"
        if r.status_code == 200:
            rp = RobotFileParser()
            rp.parse(r.text[:500_000].splitlines())
            return "parser", rp
        if r.status_code in (401, 403) or r.status_code >= 500:
            return "deny", f"robots.txt HTTP {r.status_code}"
        return "allow", None

    async def allowed(self, url: str) -> tuple[bool, str]:
        if not self.enabled:
            return True, "robots check disabled"
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        now = time.monotonic()
        ent = self._cache.get(origin)
        if ent is None or ent[0] < now:
            async with self._locks.setdefault(origin, asyncio.Lock()):
                ent = self._cache.get(origin)
                if ent is None or ent[0] < now:
                    kind, val = await self._load(origin)
                    ent = (time.monotonic() + (self.TTL_FAIL if kind == "deny" else self.TTL_OK), kind, val)
                    self._cache[origin] = ent
        _, kind, val = ent
        if kind == "allow":
            return True, "no robots.txt"
        if kind == "deny":
            return False, str(val)
        ok = val.can_fetch("*", url) and val.can_fetch("TutorBot", url)  # type: ignore[union-attr]
        return ok, "allowed by robots.txt" if ok else "disallowed by robots.txt"


class ContentFilter:
    """Strict pre-brain gate: explicit/irrelevant/low-quality content never passes."""

    BLOCKED_TERMS = re.compile(
        r"\b(porn\w*|xxx|nsfw|hentai|nude\w*|naked|erotic\w*|onlyfans|sex\s?cam\w*|"
        r"escort\s?service\w*|fetish\w*|gore|snuff|beheading|rape|incest|"
        r"casino|betting|viagra|cialis)\b", re.I)
    BLOCKED_DOMAINS = {"pornhub.com", "xvideos.com", "xnxx.com", "xhamster.com",
                       "redtube.com", "onlyfans.com", "4chan.org", "8kun.top"}

    # Keep noisy, account-centered social networks and piracy sources out of
    # search. Publishers/course platforms are checked page-by-page below:
    # many host free public lessons even when other pages require an account.
    RESTRICTED_DOMAINS = {
        "facebook.com", "instagram.com", "linkedin.com", "twitter.com", "x.com", "tiktok.com",
        "snapchat.com", "discord.com",
        "thepiratebay.org", "1337x.to", "rarbg.to", "sci-hub.se", "sci-hub.ru", "libgen.is", "libgen.rs",
        "z-lib.org",
    }
    LOGIN_PATH = re.compile(r"/(log-?in|sign-?in|signin|sign_in|signup|sign-up|register|sso|subscribe|"
                            r"subscription|paywall|checkout)(/|$|\?)", re.I)
    WALL_TITLE = re.compile(r"^\s*(just a moment|attention required|access denied|forbidden|403|401|"
                            r"sign in|log in|login|are you a robot|verify you are human|"
                            r"checking your browser|captcha)", re.I)
    WALL_TEXT = re.compile(
        r"(subscribe (now )?to (continue|keep) reading|subscribers? only|sign in to (continue|read|view)|"
        r"log ?in to (continue|view|read)|create (a free )?account to (continue|read)|"
        r"you must be (logged|signed) in|members? only|premium content|"
        r"this content is (for|available to) (subscribers|members)|verify (that )?you are (a )?human|"
        r"are you a robot|enable javascript and cookies|checking your browser|access denied|"
        r"403 forbidden|captcha|you must be (over )?18|age verification|confirm your age|"
        r"your access to this (site|page) has been|unusual traffic)", re.I)

    EN_STOP = frozenset("the and of to a in is it that for on with as are this be by or an at from".split())

    def english_ratio(self, text: str) -> float:
        toks = text.lower().split()
        return sum(t.strip(".,;:!?()\"'") in self.EN_STOP for t in toks) / max(len(toks), 1)

    def __init__(self, extra_blocked: str = "", require_english: bool = True):
        self.require_english = require_english
        self.seen_hashes: set[str] = set()
        extra = {d.strip().lower() for d in extra_blocked.split(",") if d.strip()}
        self.blocked_domains = self.BLOCKED_DOMAINS | self.RESTRICTED_DOMAINS | extra
        self.runtime_blocked: set[str] = set()  # hosts that proved restricted this session

    def mark_restricted(self, url: str) -> None:
        host = (urlparse(url).hostname or "").lower()
        if host:
            self.runtime_blocked.add(host)

    def redirect_reason(self, original: str, final: str) -> str | None:
        """Why a post-redirect URL is unacceptable (login wall / blocked host), else None."""
        if not self.url_ok(final):
            return "redirected to a blocked/restricted host"
        if final.split("#")[0] != original.split("#")[0] and \
                self.LOGIN_PATH.search(urlparse(final).path or "/"):
            return "redirected to a login/paywall page"
        return None

    def restricted_reason(self, title: str, body: str) -> str | None:
        """Detects CAPTCHA / login / paywall / age-gate interstitials after extraction."""
        if self.WALL_TITLE.search(title or ""):
            return f"interstitial page title '{(title or '')[:40]}'"
        if len(body.split()) < 500 and self.WALL_TEXT.search(body[:4000]):
            return "login/paywall/CAPTCHA/age-gate wall"
        return None

    def url_ok(self, url: str) -> bool:
        if not is_url_allowed(url):
            return False
        p = urlparse(url)
        host = p.hostname.lower()
        if host == "localhost" or host.endswith((".local", ".internal", ".onion")):
            return False
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified:
                return False
        except ValueError:
            pass  # normal hostname
        return not any(host == d or host.endswith("." + d)
                       for d in (self.blocked_domains | self.runtime_blocked))

    BAD_EXT = (".pdf", ".zip", ".rar", ".7z", ".exe", ".msi", ".dmg", ".iso", ".mp3", ".mp4",
               ".avi", ".mkv", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx", ".apk")

    def meta_ok(self, hit: Hit) -> bool:
        if not self.url_ok(hit.link):
            return False
        path = urlparse(hit.link).path.lower()
        if hit.kind == "text":
            host = (urlparse(hit.link).hostname or "").lower()
            if path.endswith(self.BAD_EXT) or "youtube.com" in host or host == "youtu.be":
                return False  # binaries / video pages are not HTML lessons
        return not self.BLOCKED_TERMS.search(f"{hit.title} {hit.snippet} {hit.link}")

    def text_ok(self, text: str, keywords: list[str], min_words: int = 60) -> tuple[bool, str]:
        if len(text.split()) < min_words:
            return False, "too short"
        printable = sum(c.isprintable() or c in "\n\t" for c in text) / max(len(text), 1)
        if printable < 0.9:
            return False, "non-printable noise"
        hits = self.BLOCKED_TERMS.findall(text)
        if hits:
            return False, f"blocked terms ({len(hits)})"
        if self.require_english and len(text.split()) >= 40 and self.english_ratio(text) < 0.08:
            return False, "not English"
        low = text.lower()
        if not any(k.lower() in low for k in keywords):
            return False, "irrelevant to subject"
        h = hashlib.sha1(low.encode("utf-8", "ignore")).hexdigest()
        if h in self.seen_hashes:
            return False, "duplicate"
        self.seen_hashes.add(h)
        return True, "ok"


FOUNDATION_TOPIC_STOPWORDS = {
    "and", "for", "the", "with", "from", "into", "about", "very", "young",
    "beginner", "beginners", "beginner's", "basic", "simple", "first", "everyday",
    "familiar", "common", "clear", "short", "practice", "explained", "learning",
    "lesson", "lessons", "examples", "example", "people",
}


def foundation_topic_relevant(topic: str, title: str, snippet: str, body: str) -> bool:
    """Require multiple topic-specific anchors for foundation lessons.

    The ordinary phase keyword check accepts any one broad word (for example,
    ``word``), which can let unrelated articles through. This second check
    verifies overlap with the actual current starter topic.
    """
    anchors = {word for word in re.findall(r"[a-z]{3,}", topic.lower())
               if word not in FOUNDATION_TOPIC_STOPWORDS}
    if not anchors:
        return True

    def variants(word: str) -> set[str]:
        forms = {word}
        if len(word) > 5 and word.endswith("ing"):
            forms.add(word[:-3])
        if len(word) > 4 and word.endswith("ies"):
            forms.add(word[:-3] + "y")
        if len(word) > 4 and word.endswith("es"):
            forms.add(word[:-2])
        if len(word) > 3 and word.endswith("s"):
            forms.add(word[:-1])
        if len(word) > 4 and word.endswith("ed"):
            forms.add(word[:-2])
        return forms

    title_words = set(re.findall(r"[a-z]{3,}", f"{title} {snippet}".lower()))
    body_words = set(re.findall(r"[a-z]{3,}", body.lower()))
    matched = 0
    for anchor in anchors:
        forms = variants(anchor)
        if forms & (title_words | body_words):
            matched += 1
    return matched >= min(2, len(anchors))


# --------------------------------------------------------------------------- #
# 2. PARALLEL CURRICULUM MANAGER
# --------------------------------------------------------------------------- #
PHASE_NAMES = {
    0: "Foundations: sounds, letters, and sensory basics",
    1: "First words: names, listening, and simple speaking",
    2: "Everyday language: short sentences and descriptions",
    3: "Growing communication: simple reading, writing, and stories",
    4: "Foundation mastery: reading, writing, speaking, hearing, and seeing",
    5: "Academic foundations: numbers, math, and scientific thinking",
    6: "Programming and computer science",
    7: "Natural sciences: biology, chemistry, and physics",
    8: "Engineering: design, systems, and practical problem solving",
    9: "Medical and health sciences",
    10: "Advanced interdisciplinary study and self-directed projects",
    11: "Open-world skills and subjects (ongoing)",
}
MAX_PHASE = max(PHASE_NAMES)
CYBER_QUERY = re.compile(
    r"\b(cybersecurity|cyber|ethical hacking|hacking|penetration test|vulnerabilit\w*|"
    r"web security|network security|password security|malware analysis|incident response|digital forensics)\b",
    re.I)
CYBER_SEARCH_DOMAINS = ("portswigger.net/web-security", "owasp.org", "nist.gov")
CYBER_ALLOWED_HOSTS = ("portswigger.net", "owasp.org", "nist.gov")

TEMPLATES = {
    0: {"text": ["{t} for very young beginners with clear examples", "introducing {t} with simple words"],
        "image": ["{t} picture chart for beginners", "{t} labeled picture for children"],
        "video": ["{t} beginner lesson with clear narration"]},
    1: {"text": ["{t} first words and simple descriptions", "{t} definition for beginners",
                 "{t} basic vocabulary with example sentences"],
        "image": ["{t} labeled picture for beginners", "{t} simple illustration"],
        "video": ["{t} beginner vocabulary lesson"]},
    2: {"text": ["{t} explained with everyday examples", "{t} simple reasoning for beginners",
                 "{t} step by step with examples"],
        "image": ["{t} simple diagram with labels", "{t} illustrated example"],
        "video": ["{t} explained step by step"]},
    3: {"text": ["{t} beginner guide with examples", "how to {t} step by step tutorial",
                 "{t} common patterns and structure explained"],
        "image": ["{t} flowchart step by step", "{t} interface or process diagram"],
        "video": ["{t} beginner walkthrough", "{t} step by step tutorial"]},
    4: {"text": ["{t} everyday English for beginners", "{t} simple words and clear examples",
                 "practice {t} with a short beginner activity"],
        "image": ["{t} simple everyday picture with labels"],
        "video": ["{t} short beginner lesson", "{t} simple everyday practice"]},
    5: {"text": ["{t} explained from first principles with everyday examples", "{t} beginner lesson and practice"],
        "image": ["{t} simple labeled diagram"], "video": ["{t} beginner lesson with examples"]},
    6: {"text": ["{t} beginner tutorial with small examples", "how to {t} step by step"],
        "image": ["{t} simple labeled diagram"], "video": ["{t} beginner coding lesson"]},
    7: {"text": ["{t} explained for learners with examples", "{t} introductory science lesson"],
        "image": ["{t} labeled science diagram"], "video": ["{t} introductory science lesson"]},
    8: {"text": ["{t} explained with practical examples", "{t} introductory engineering lesson"],
        "image": ["{t} labeled engineering diagram"], "video": ["{t} engineering lesson for learners"]},
    9: {"text": ["{t} basic health science explained for learners", "{t} introductory medical science lesson"],
        "image": ["{t} labeled educational health diagram"], "video": ["{t} introductory health science lesson"]},
    10: {"text": ["{t} interdisciplinary project for learners", "{t} advanced topic explained step by step"],
         "image": ["{t} labeled system diagram"], "video": ["{t} advanced educational lecture"]},
    11: {"text": ["{t} explained step by step for learners", "how to practice {t} with a practical example"],
         "image": ["{t} illustrated beginner guide"], "video": ["{t} practical lesson and demonstration"]},
}
MODALITY_WEIGHTS = {
    0: {"text": 0.7, "image": 0.2, "video": 0.1},
    1: {"text": 0.65, "image": 0.2, "video": 0.15},
    2: {"text": 0.6, "image": 0.1, "video": 0.3},
    3: {"text": 0.55, "image": 0.1, "video": 0.35},
    4: {"text": 0.45, "image": 0.05, "video": 0.5},
    5: {"text": 0.6, "image": 0.1, "video": 0.3},
    6: {"text": 0.6, "image": 0.05, "video": 0.35},
    7: {"text": 0.55, "image": 0.15, "video": 0.3},
    8: {"text": 0.55, "image": 0.15, "video": 0.3},
    9: {"text": 0.6, "image": 0.1, "video": 0.3},
    10: {"text": 0.5, "image": 0.1, "video": 0.4},
    11: {"text": 0.6, "image": 0.1, "video": 0.3},
}


@dataclass(frozen=True)
class RelationalPuzzle:
    index: int
    family: str
    prompt: str
    answer: str

    @property
    def training_text(self) -> str:
        return f"User: {self.prompt}\nKAIN: {self.answer}\n"


class RelationalPuzzleGenerator:
    """Pure deterministic lesson source for symbol mapping and dependency practice.

    Generated items have exact answers and require no web page, external model,
    or English subject vocabulary. They teach narrow symbolic patterns only.
    """

    SYMBOLS = "ABCDEFGHJKLMNPQRSTUVWXYZ"

    def generate(self, index: int, phase: int = 0) -> RelationalPuzzle:
        if index < 0 or phase < 0:
            raise ValueError("index and phase must be non-negative")
        family_index = index % 4
        offset = (index // 4 + phase * 3) % (len(self.SYMBOLS) - 4)
        a, b, c, d, e = self.SYMBOLS[offset:offset + 5]
        if family_index == 0:
            return RelationalPuzzle(index, "forward mapping",
                                    f"R({a})={b}; R({b})={c}; Q:R({a})=", b)
        if family_index == 1:
            return RelationalPuzzle(index, "inverse mapping",
                                    f"R({a})={b}; R({b})={c}; Q:?<->{c}", b)
        if family_index == 2:
            return RelationalPuzzle(index, "tree relation",
                                    f"T({a},L)={b}; T({a},R)={c}; T({b},L)={d}; "
                                    f"T({b},R)={e}; Q:T({b},R)=", e)
        value = (index // 4 + phase) % 9
        return RelationalPuzzle(index, "variable dependency",
                                f"x={value}; y=x+2; z=y+3; Q:z=", str(value + 5))


@dataclass
class Subject:
    name: str
    keywords: list[str]
    seeds: dict[int, list[str]]
    phase: int = 0
    lessons_in_phase: int = 0
    total_lessons: int = 0
    total_bytes: int = 0
    cursors: dict[str, int] = field(default_factory=dict)  # query -> next start
    seen_urls: list[str] = field(default_factory=list)
    phase_keywords: dict[int, list[str]] = field(default_factory=dict)
    topic_cursor: int = 0
    current_topic: str = ""
    topic_lessons: dict[str, int] = field(default_factory=dict)


def load_world_skill_topics() -> list[str]:
    """Load the editable lifelong skills catalogue; skip malformed entries safely."""
    path = ROOT / "world_skills.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        topics = []
        for domain in data.get("domains", []):
            if not isinstance(domain, dict):
                continue
            name = str(domain.get("name", "")).strip()
            for topic in domain.get("topics", []):
                topic = str(topic).strip()
                if topic:
                    topics.append(f"{name}: {topic}" if name else topic)
        return topics
    except (OSError, ValueError, TypeError, AttributeError):
        log("CURRIC", f"could not read {path.name}; using built-in world skills", "yellow")
        return ["computer laptop and mobile phone skills", "creative art and rendering skills",
                "academic science and engineering skills", "everyday practical and professional skills"]


def default_subjects() -> list[Subject]:
    world_topics = load_world_skill_topics()
    world_keywords = sorted({word for topic in world_topics
                             for word in re.findall(r"[a-z]{3,}", topic.lower())})
    return [
        # One sequential path enforces basic-language/perception mastery
        # before the Tutor can introduce academic and technical material.
        Subject("language and perception",
                ["letter", "sound", "word", "color", "shape", "object", "phonics", "alphabet",
                 "speak", "listen", "write", "see", "picture", "name", "everyday", "greeting"],
                {0: ["alphabet letter names and sounds for beginners", "simple phonics and spoken sounds",
                     "first everyday words and common object names", "colors and basic shapes names",
                     "simple listening and speaking words", "beginner handwriting alphabet letters",
                     "common animals people foods and household objects vocabulary"],
                 1: ["first vocabulary words and simple sentences", "common object names and descriptions",
                     "simple greetings and questions", "basic listening and speaking practice",
                     "beginner reading and writing short words"],
                 2: ["everyday sentences and short stories for beginners", "describe familiar objects and pictures",
                     "simple everyday words for size color and location", "follow and explain familiar daily routines",
                     "read and write short sentences"],
                 3: ["read and write short beginner stories", "describe people animals and familiar places",
                     "simple conversation practice greetings and questions", "listen to and retell a short story",
                     "write a few sentences about a familiar picture"],
                 4: ["everyday conversation practice for beginner English learners",
                     "describe familiar scenes and everyday activities", "read a simple story and retell its meaning",
                     "write a short message using common words", "listen and respond to simple everyday questions"],
                 5: ["counting and number sense for beginners", "basic addition and subtraction with objects",
                     "measurement time and simple graphs", "scientific observation and asking simple questions",
                     "basic math and science vocabulary"],
                 6: ["beginner programming with Python variables and simple instructions",
                     "write simple Python programs with input and output", "beginner coding loops and conditions",
                     "debugging small Python examples", "computer science basics for new learners"],
                 7: ["introductory biology cells and living things", "basic human biology and body systems",
                     "introductory chemistry atoms and materials", "beginner physics forces and energy",
                     "scientific method and simple experiments"],
                 8: ["engineering design process for beginners", "mechanical engineering simple machines",
                     "electrical engineering circuits basics", "civil engineering structures for learners",
                     "engineering design constraints and testing"],
                 9: ["human anatomy and physiology educational basics", "introductory medical science and health",
                     "basic nutrition and public health", "how the human body systems work",
                     "medical science for students with safety and evidence"],
                 10: ["interdisciplinary science engineering coding project for learners",
                      "advanced mathematics science and technology explained", "independent research project planning",
                      "combine programming engineering and scientific reasoning",
                      "advanced learning project with evidence and practical application"],
                 11: world_topics},
                phase_keywords={
                 0: ["letter", "sound", "word", "color", "shape", "object", "phonics", "alphabet", "speak", "listen", "write", "picture"],
                 1: ["word", "name", "sound", "speak", "listen", "write", "read", "greeting"],
                 2: ["sentence", "story", "object", "picture", "color", "location", "read", "write"],
                 3: ["story", "describe", "conversation", "listen", "write", "picture", "read"],
                 4: ["conversation", "scene", "story", "message", "listen", "question", "read", "write"],
                 5: ["number", "count", "math", "addition", "subtraction", "measurement", "science", "graph"],
                 6: ["program", "python", "code", "coding", "variable", "loop", "computer", "debug"],
                 7: ["biology", "cell", "chemistry", "atom", "physics", "force", "energy", "experiment"],
                 8: ["engineering", "mechanical", "electrical", "civil", "circuit", "structure", "design"],
                 9: ["medical", "health", "anatomy", "physiology", "body", "nutrition", "medicine"],
                 10: ["science", "engineering", "coding", "mathematics", "research", "project", "technology"],
                 11: world_keywords}),
    ]


class Curriculum:
    """State machine tracking every subject's phase and mastery side by side."""

    PROGRESS = ("phase", "lessons_in_phase", "total_lessons", "total_bytes", "cursors", "seen_urls",
                "topic_cursor", "topic_lessons")

    def __init__(self, cfg: Config, subjects: list[Subject] | None = None):
        self.cfg = cfg
        self.subjects = subjects or default_subjects()
        self.state: dict = {}  # free-form persisted state

    # ---- mastery ---------------------------------------------------------- #
    def phase_mastery(self, s: Subject) -> float:
        """Lesson exposure progress; passing lessons is not evidence of mastery."""
        return min(1.0, s.lessons_in_phase / max(1, self.cfg.lessons_per_phase))

    def overall(self, s: Subject) -> float:
        return (s.phase + self.phase_mastery(s)) / (MAX_PHASE + 1)

    def pick_subject(self) -> Subject:
        self.apply_mastery_assessments()
        weights = [max(0.05, 1.05 - self.overall(s)) for s in self.subjects]  # favor laggards
        s = random.choices(self.subjects, weights=weights, k=1)[0]
        log("CURRIC", f"picked '{s.name}' | phase {s.phase} ({PHASE_NAMES[s.phase]}) "
                      f"| lesson exposure {self.phase_mastery(s):.0%} | overall {self.overall(s):.0%}", "magenta")
        return s

    def pick_modality(self, s: Subject, enabled: set[str] | None = None) -> str:
        enabled = {"text", "image"} if enabled is None else enabled
        w = {m: v for m, v in MODALITY_WEIGHTS[s.phase].items() if m in enabled}
        if not any(w.values()):
            w = {"text": 1.0}
        return random.choices(list(w), weights=list(w.values()), k=1)[0]

    def next_query(self, s: Subject, modality: str) -> tuple[str, int]:
        for _ in range(30):
            if s.phase == 0:
                topics = s.seeds[s.phase]
                if not topics:
                    raise ValueError("Phase 0 foundation topic list is empty")
                topic = topics[s.topic_cursor % len(topics)]
                s.current_topic = topic
            elif s.phase == MAX_PHASE:
                topics = s.seeds[s.phase]
                if not topics:
                    raise ValueError("open-world skills catalogue contains no topics")
                topic = topics[s.topic_cursor % len(topics)]
                s.current_topic = topic
                total = len(topics)
                completed = sum(1 for item in topics if s.topic_lessons.get(item, 0) > 0)
                log("SKILL", f"topic {s.topic_cursor % total + 1}/{total}: {topic} | "
                             f"{completed}/{total} topics have accepted lessons", "cyan")
            else:
                topic = random.choice(s.seeds[s.phase])
                s.current_topic = topic
            tpl = random.choice(TEMPLATES[s.phase][modality])
            query = tpl.format(t=topic)
            if s.name != "language and perception" and s.name.split()[0].lower() not in query.lower():
                query = f"{query} {s.name}"  # keep every query anchored to its subject
            start = s.cursors.get(f"{modality}:{query}", 1)
            if start <= 41:  # DDG rarely returns more than ~50 results/query
                return query, start
        s.cursors.clear()
        return self.next_query(s, modality)

    def advance_cursor(self, s: Subject, modality: str, query: str, start: int) -> None:
        s.cursors[f"{modality}:{query}"] = start + 10
        if s.phase == MAX_PHASE and s.seeds[s.phase]:
            s.topic_cursor = (s.topic_cursor + 1) % len(s.seeds[s.phase])

    def record(self, s: Subject, url: str, nbytes: int,
               advance_foundation: bool = True) -> None:
        s.lessons_in_phase += 1
        s.total_lessons += 1
        s.total_bytes += nbytes
        s.seen_urls = (s.seen_urls + [url])[-3000:]
        if advance_foundation and s.phase == 0 and s.seeds[0]:
            s.topic_cursor = (s.topic_cursor + 1) % len(s.seeds[0])
            log("CURRIC", f"Phase 0 accepted lesson; next foundation topic: "
                          f"{s.seeds[0][s.topic_cursor]}", "cyan")
        if s.phase == MAX_PHASE and s.current_topic:
            s.topic_lessons[s.current_topic] = s.topic_lessons.get(s.current_topic, 0) + 1
            log("SKILL", f"accepted lesson for '{s.current_topic}' "
                         f"({s.topic_lessons[s.current_topic]} accepted)", "green")
        if s.lessons_in_phase == self.cfg.lessons_per_phase:
            if s.phase == MAX_PHASE:
                log("CURRIC", "open-world catalogue reached its first exposure quota; exploration continues "
                              "across the full skills catalogue", "yellow")
            else:
                log("CURRIC", f"'{s.name}' completed the phase exposure quota; a passing mastery assessment "
                              "is still required before advancing", "yellow")

    def apply_mastery_assessments(self) -> int:
        """Promote only subjects with enough lessons and a passing human-rated exam."""
        path = self.cfg.mastery_ledger
        applied = set(self.state.get("applied_mastery_ids", []))
        if not path.exists():
            return 0
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            log("MASTERY", f"could not read assessment ledger: {exc}", "red")
            return 0
        promoted = 0
        for line in lines:
            try:
                result = json.loads(line)
                assessment_id = str(result["assessment_id"])
                if assessment_id in applied:
                    continue
                subject = next((item for item in self.subjects if item.name == result.get("subject")), None)
                phase = int(result["phase"])
                score = float(result["score"])
                assessed_checkpoint = result.get("checkpoint_path")
                active_path = self.cfg.checkpoint_path.resolve()
                checkpoint_matches = (bool(assessed_checkpoint)
                                       and Path(assessed_checkpoint).resolve() == active_path)
                assessed_hash = str(result.get("checkpoint_sha256", "")).lower()
                valid_hash = len(assessed_hash) == 64 and all(c in "0123456789abcdef" for c in assessed_hash)
                active_hash_matches = (valid_hash and active_path.is_file()
                                       and _sha256_file(active_path) == assessed_hash)
                declared_stable = result.get("stable_checkpoint_path")
                stable_path = _stable_checkpoint_path(active_path).resolve()
                stable_path_matches = (bool(declared_stable)
                                       and Path(declared_stable).resolve() == stable_path)
                stable_snapshot_ok = (
                    result.get("stable_checkpoint_saved") is True
                    and stable_path_matches and valid_hash and stable_path.is_file()
                    and _sha256_file(stable_path) == assessed_hash
                )
                items = result.get("items")
                item_evidence_ok = (
                    isinstance(items, list) and len(items) == 5
                    and all(isinstance(item, dict) and isinstance(item.get("task"), str)
                            and bool(item["task"].strip()) and isinstance(item.get("human_pass"), bool)
                            for item in items)
                )
                score_matches_items = (item_evidence_ok and score == sum(
                    int(item["human_pass"]) for item in items) / 5)
                if not checkpoint_matches:
                    log("MASTERY", f"ignored assessment for a different checkpoint: {assessed_checkpoint}", "yellow")
                    continue
                if not active_hash_matches:
                    log("MASTERY", "ignored assessment: active checkpoint is missing or changed since the exam", "yellow")
                    continue
                if not stable_snapshot_ok:
                    log("MASTERY", "ignored assessment: stable checkpoint does not match the examined weights", "yellow")
                    continue
                if not score_matches_items:
                    log("MASTERY", "ignored assessment: score does not match five complete human ratings", "yellow")
                    continue
                if (subject is None or phase != subject.phase or phase >= MAX_PHASE
                        or result.get("passed") is not True or not math.isfinite(score)
                        or not 0.8 <= score <= 1.0
                        or subject.lessons_in_phase < self.cfg.lessons_per_phase):
                    continue
                subject.phase += 1
                subject.lessons_in_phase = 0
                applied.add(assessment_id)
                promoted += 1
                log("MASTERY", f"{subject.name} passed phase {phase} ({score:.0%}); advanced to "
                               f"phase {subject.phase} ({PHASE_NAMES[subject.phase]})", "bold green")
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
                continue
        self.state["applied_mastery_ids"] = sorted(applied)
        return promoted

    # ---- persistence ------------------------------------------------------ #
    def save(self) -> None:
        data = {"version": 5, "state": self.state,
                "subjects": {s.name: {k: getattr(s, k) for k in self.PROGRESS} for s in self.subjects}}
        tmp = self.cfg.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
        tmp.replace(self.cfg.state_file)

    def load(self) -> None:
        """Restore PROGRESS only; seeds/keywords always come from the current code."""
        if not self.cfg.state_file.exists():
            return
        try:
            data = json.loads(self.cfg.state_file.read_text(encoding="utf-8"))
            version = int(data.get("version", 1))
            saved = data.get("subjects", {})
            if isinstance(saved, list):  # v1 format
                saved = {d["name"]: d for d in saved if isinstance(d, dict) and "name" in d}
            restored = 0
            for s in self.subjects:
                d = saved.get(s.name)
                if not isinstance(d, dict):
                    continue
                if version < 3:
                    # Earlier curricula started at phase 1 and used incompatible
                    # phase meanings. Re-start at the requested infancy stage.
                    d = dict(d, phase=0, lessons_in_phase=0, cursors={}, seen_urls=[])
                try:  # parse everything first, assign only if all fields are valid
                    vals = dict(
                        phase=min(MAX_PHASE, max(0, int(d.get("phase", 0)))),
                        lessons_in_phase=max(0, int(d.get("lessons_in_phase", 0))),
                        total_lessons=max(0, int(d.get("total_lessons", 0))),
                        total_bytes=max(0, int(d.get("total_bytes", 0))),
                        cursors={str(k): int(v) for k, v in dict(d.get("cursors", {})).items()},
                        seen_urls=[str(u) for u in list(d.get("seen_urls", []))][-3000:],
                        topic_cursor=max(0, int(d.get("topic_cursor", 0))),
                        topic_lessons={str(k): max(0, int(v))
                                       for k, v in dict(d.get("topic_lessons", {})).items()})
                except (TypeError, ValueError) as e:
                    log("CURRIC", f"saved progress for '{s.name}' is invalid ({e}); starting it fresh", "red")
                    continue
                for k, v in vals.items():
                    setattr(s, k, v)
                restored += 1
            st = data.get("state", {})
            self.state = st if isinstance(st, dict) else {}
            retired = {name: saved[name] for name in saved
                       if name not in {subject.name for subject in self.subjects}}
            if retired:
                # Preserve old software/math/cooking counters for audit, but
                # never count them as a child's language/perception progress.
                self.state.setdefault("retired_subject_progress", retired)
                log("CURRIC", "archived progress for retired subjects; the new foundation track starts separately", "yellow")
            log("CURRIC", f"resumed {restored}/{len(self.subjects)} subjects from "
                          f"{self.cfg.state_file.name}", "magenta")
        except Exception as e:  # corrupt state -> keep fresh defaults
            log("CURRIC", f"state load failed ({type(e).__name__}: {e}); starting fresh", "red")


# --------------------------------------------------------------------------- #
# 3. MULTIMODAL SENSORY EXTRACTION
# --------------------------------------------------------------------------- #
class BrowserFetcher:
    def __init__(self):
        self._pw = None
        self._browser = None

    async def start(self) -> None:
        try:
            from playwright.async_api import async_playwright
            self._pw = await async_playwright().start()
            self._browser = await self._pw.chromium.launch(headless=True)
            log("BROWSER", "Playwright Chromium ready (headless)", "green")
        except Exception as e:
            self._browser = None
            log("BROWSER", f"Playwright unavailable ({type(e).__name__}); falling back to plain HTTP. "
                           f"Run: playwright install chromium", "red")

    async def close(self) -> None:
        if self._browser:
            await self._browser.close()
        if self._pw:
            await self._pw.stop()

    async def fetch_html(self, url: str, guard=None) -> str:
        """guard(final_url) -> reason|None; a reason aborts the fetch as RestrictedAccess."""
        if not is_url_allowed(url):
            raise RestrictedAccess("source URL is outside the approved source list")

        def _check_final(final: str) -> None:
            if not is_url_allowed(final):
                raise RestrictedAccess("request target is outside the approved source list")
            reason = guard(final) if guard else None
            if reason:
                raise RestrictedAccess(reason)

        if self._browser is None:
            async with httpx.AsyncClient(headers={"User-Agent": UA}, follow_redirects=False, timeout=25) as c:
                current_url = url
                for _ in range(11):
                    r = await c.get(current_url)
                    if r.status_code not in {301, 302, 303, 307, 308}:
                        break
                    location = r.headers.get("location")
                    if not location:
                        raise RestrictedAccess("redirect response had no Location header")
                    current_url = safe_redirect_url(current_url, location)
                    _check_final(current_url)
                else:
                    raise RestrictedAccess("page exceeded the redirect limit")
                if r.status_code in RESTRICTED_STATUS:
                    raise RestrictedAccess(f"HTTP {r.status_code}")
                r.raise_for_status()
                _check_final(str(r.url))
                if "html" not in r.headers.get("content-type", "html"):
                    raise ValueError("not an HTML page")
                return r.text
        ctx = await self._browser.new_context(user_agent=UA)
        try:
            page = await ctx.new_page()

            async def _route(route):
                if route.request.resource_type in ("image", "media", "font"):
                    await route.abort()
                else:
                    try:
                        _check_final(route.request.url)
                    except RestrictedAccess:
                        await route.abort()
                    else:
                        await route.continue_()
            await page.route("**/*", _route)
            resp = await page.goto(url, wait_until="domcontentloaded", timeout=30000)
            if resp is not None:
                if resp.status in RESTRICTED_STATUS:
                    raise RestrictedAccess(f"HTTP {resp.status}")
                if resp.status >= 400:  # never ingest 404/500 error pages as lessons
                    raise ValueError(f"HTTP {resp.status}")
            _check_final(page.url)
            await page.wait_for_timeout(800)
            return await page.content()
        finally:
            await ctx.close()


class TextExtractor:
    DROP = ["script", "style", "nav", "footer", "header", "aside", "form", "noscript",
            "svg", "iframe", "button", "figure"]

    @classmethod
    def extract(cls, html: str) -> tuple[str, str]:
        soup = BeautifulSoup(html, "html.parser")
        for m in soup.find_all("meta", attrs={"name": re.compile(r"^(robots|googlebot)$", re.I)}):
            if re.search(r"noai|noimageai", m.get("content", "") or "", re.I):
                raise RestrictedAccess("page opts out of AI use (meta robots noai)", ban_host=False)
        title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
        for t in soup(cls.DROP):
            t.decompose()
        root = soup.find("article") or soup.find("main") or soup.body or soup
        lines: list[str] = []
        seen: set[str] = set()
        for el in root.find_all(["h1", "h2", "h3", "p", "li", "pre", "blockquote"]):
            txt = el.get_text(" ", strip=True)
            if len(txt) < 25 and el.name not in ("h1", "h2", "h3"):
                continue
            if txt in seen:
                continue
            seen.add(txt)
            lines.append(f"## {txt}" if el.name in ("h1", "h2", "h3") else txt)
        text = re.sub(r"[ \t]+", " ", "\n".join(lines))
        return title, re.sub(r"\n{3,}", "\n\n", text).strip()


class ImageExtractor:
    MAX_BYTES = 8 * 1024 * 1024

    def __init__(self, vision_checkpoint: Path | None = None):
        self.vision_checkpoint = vision_checkpoint or ROOT / "phase0_vision.pt"
        self._vision_model = None
        self._vision_device = None

    def _vision_caption(self, img: Image.Image) -> str:
        """Run the optional local shape/color sensor; keep its output explicitly tentative."""
        if not self.vision_checkpoint.is_file():
            return ""
        try:
            from vision_sensory import choose_device, load_model, predict_image

            if self._vision_model is None:
                self._vision_device = choose_device()
                self._vision_model = load_model(self.vision_checkpoint, self._vision_device)
            prediction = predict_image(self._vision_model, img, self._vision_device)
            if not prediction.in_scope:
                return "Local primitive-vision model abstained: image is outside its narrow simple-shape scope."
            return (
                "Local primitive-vision model hypothesis (may be wrong for ordinary web photos): "
                f"{prediction.to_text()} This model only knows basic shapes and colors."
            )
        except Exception as exc:
            log("VISION", f"optional image model unavailable: {type(exc).__name__}: {exc}", "yellow")
            return ""

    @staticmethod
    def describe_shapes(img: Image.Image) -> str:
        """Lightweight structural description (no OpenCV needed)."""
        w, h = img.size
        small = img.convert("L").resize((64, 64))
        edges = small.filter(ImageFilter.FIND_EDGES)
        px = list(edges.getdata())
        density = sum(1 for p in px if p > 40) / len(px)
        quant = img.convert("RGB").resize((32, 32)).quantize(4).convert("RGB")
        cols = sorted(quant.getcolors() or [], reverse=True)[:3]
        palette = ", ".join("#%02x%02x%02x" % c for _, c in cols)
        orient = "wide" if w > h * 1.2 else "tall" if h > w * 1.2 else "square-ish"
        busy = "line-art/simple" if density < 0.08 else "moderately detailed" if density < 0.2 else "dense/complex"
        return f"Image {w}x{h}px, {orient}, {busy} (edge density {density:.2f}), dominant colors {palette}."

    async def extract(self, url: str, guard=None) -> str:
        """Download (size-capped, streamed) and OCR an image. guard(final_url)->reason|None."""
        if not is_url_allowed(url):
            raise RestrictedAccess("image URL is outside the approved source list")
        async with httpx.AsyncClient(headers={"User-Agent": UA}, follow_redirects=False, timeout=20) as c:
            current_url = url
            for _ in range(11):
                async with c.stream("GET", current_url) as r:
                    if r.status_code in {301, 302, 303, 307, 308}:
                        location = r.headers.get("location")
                        if not location:
                            raise RestrictedAccess("image redirect had no Location header")
                        current_url = safe_redirect_url(current_url, location)
                        reason = guard(current_url) if guard else None
                        if reason:
                            raise RestrictedAccess(reason)
                        continue
                    if r.status_code in RESTRICTED_STATUS:
                        raise RestrictedAccess(f"HTTP {r.status_code}")
                    r.raise_for_status()
                    reason = guard(str(r.url)) if guard else None
                    if reason:
                        raise RestrictedAccess(reason)
                    if not r.headers.get("content-type", "").startswith("image/"):
                        raise ValueError("not an image")
                    buf = bytearray()
                    async for chunk in r.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > self.MAX_BYTES:
                            raise ValueError("image too large")
                    data = bytes(buf)
                    break
            else:
                raise RestrictedAccess("image exceeded the redirect limit")

        def _work() -> str:
            if pytesseract is None:
                raise RuntimeError("pytesseract not installed")
            img = Image.open(io.BytesIO(data))
            img.load()
            vision_note = self._vision_caption(img)
            if min(img.size) < 600:  # upscale small images for better OCR
                f = 600 / min(img.size)
                img = img.resize((int(img.width * f), int(img.height * f)))
            ocr = pytesseract.image_to_string(img.convert("L")).strip()
            ocr = re.sub(r"\n{2,}", "\n", ocr)
            parts = [self.describe_shapes(img)]
            if vision_note:
                parts.append(vision_note)
            if ocr:
                parts.append(f"Text found in image:\n{ocr}")
            return "\n".join(parts) if len(parts) > 1 else ""
        return await asyncio.to_thread(_work)


class VideoExtractor:
    async def extract(self, _url: str) -> tuple[str, str]:
        if not is_url_allowed(_url):
            raise RestrictedAccess("video URL is outside the approved source list", ban_host=False)
        raise RestrictedAccess("video ingestion is disabled because no video host is approved",
                               ban_host=False)

    @staticmethod
    def format_procedural(segments: list[dict], window: float = 25.0) -> str:
        """Group transcript into numbered, timestamped steps."""
        steps, buf, t0 = [], [], 0.0
        for seg in segments:
            if not buf:
                t0 = seg["start"]
            buf.append(seg["text"].strip())
            if seg["end"] - t0 >= window:
                steps.append((t0, " ".join(buf)))
                buf = []
        if buf:
            steps.append((t0, " ".join(buf)))
        return "\n".join(f"Step {i} [{int(t // 60):02d}:{int(t % 60):02d}]: {txt}"
                         for i, (t, txt) in enumerate(steps, 1))


# --------------------------------------------------------------------------- #
# 4. NEURAL AUTO-FEED PIPELINE
# --------------------------------------------------------------------------- #
_TYPO = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                       "\u2014": "-", "\u2026": "...", "\u00a0": " ", "\u2044": "/", "\u2022": "-"})
_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_for_brain(text: str, ascii_only: bool = False) -> str:
    """Normalise unicode so exotic characters can't trip a from-scratch tokenizer."""
    text = unicodedata.normalize("NFKC", text).translate(_TYPO)
    text = _CONTROL.sub("", _ZERO_WIDTH.sub("", text))
    if ascii_only:
        text = text.encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[ \t]+", " ", text)


def build_payload(subject: Subject, modality: str, hit: Hit, title: str, body: str, max_chars: int,
                  ascii_only: bool = False) -> str:
    body = sanitize_for_brain(body, ascii_only)
    title = sanitize_for_brain(title or hit.title, ascii_only).replace("\n", " ")
    topic = sanitize_for_brain(subject.current_topic or title, ascii_only).replace("\n", " ")
    if len(body) > max_chars:
        cut = body[:max_chars]
        body = cut[: max(cut.rfind(". "), cut.rfind("\n"), int(max_chars * 0.8))] + "."
    representation = {
        "text": "extracted page text",
        "image": "OCR and image description text only; raw pixels are not sent to the Brain",
        "video": "Whisper speech transcript text only; raw audio and video frames are not sent to the Brain",
    }.get(modality, "text extracted from the source")
    return (f"subject: {subject.name}\n"
            f"phase: {subject.phase} ({PHASE_NAMES[subject.phase]})\n"
            f"modality: {modality}\n"
            f"brain_input_representation: {representation}\n"
            f"title: {title}\n"
            f"source: {hit.link}\n"
            f"User: Explain {topic} clearly for a learner.\n"
            f"KAIN: {body}\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_checkpoint_path(checkpoint: Path) -> Path:
    configured = os.getenv("STABLE_CHECKPOINT")
    if configured:
        return Path(configured)
    return checkpoint.with_name(f"{checkpoint.stem}.stable{checkpoint.suffix}")


class BrainBridge:
    """Routes payloads into feed_text() and drives the brain's checkpoint methods."""
    SAVE_NAMES = ("save_checkpoint", "save_state", "checkpoint", "save_brain", "save", "persist")
    LOAD_NAMES = ("load_checkpoint", "load_state", "load_brain", "load")

    def __init__(self, brain, cfg: Config):
        self.brain, self.cfg = brain, cfg
        self.lock = asyncio.Lock()
        self.fed_bytes = 0
        self.fed_lessons = 0
        self._last_ckpt = time.time()
        self._lessons_since_ckpt = 0
        self._warned = False

    def _find(self, names: tuple[str, ...], allow_override: bool = False):
        if allow_override and self.cfg.ckpt_method and hasattr(self.brain, self.cfg.ckpt_method):
            return getattr(self.brain, self.cfg.ckpt_method)
        for n in names:
            if callable(getattr(self.brain, n, None)):
                return getattr(self.brain, n)
        return None

    @staticmethod
    async def _call(fn, *args, **kwargs):
        """Run a brain method ON the event-loop thread. Deliberately NOT in a worker
        thread: brains often hold thread-affine state (sqlite connections, etc.), and
        the tutor is sequential, so briefly blocking the loop is harmless."""
        result = fn(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    async def resume(self) -> None:
        fn = self._find(self.LOAD_NAMES)
        if fn:
            try:
                if self.cfg.checkpoint_path.exists():
                    await self._call_with_checkpoint_path(fn)
                    log("BRAIN", f"resumed via brain.{fn.__name__}() from {self.cfg.checkpoint_path}", "green")
                else:
                    log("BRAIN", f"no checkpoint at {self.cfg.checkpoint_path}; starting with fresh weights", "yellow")
            except Exception as e:
                raise BrainError(f"checkpoint load failed at {self.cfg.checkpoint_path}: {e}") from e

    async def _call_with_checkpoint_path(self, fn) -> None:
        """Pass the configured checkpoint to path-aware brain methods."""
        try:
            inspect.signature(fn).bind(str(self.cfg.checkpoint_path))
        except (TypeError, ValueError):
            await self._call(fn)
        else:
            await self._call(fn, str(self.cfg.checkpoint_path))

    async def feed(self, payload: str, domain: str = "default") -> None:
        nbytes = len(payload.encode("utf-8"))
        preview = payload[:160].replace("\n", " | ")
        log("FEED", f"{nbytes:,} bytes -> brain.feed_text(epochs={self.cfg.lesson_epochs}, "
                    f"domain={domain!r})  [{preview}...]", "cyan")
        async with self.lock:
            feed_text = self.brain.feed_text
            try:
                inspect.signature(feed_text).bind(
                    payload, epochs=self.cfg.lesson_epochs, domain=domain)
            except (TypeError, ValueError):
                try:
                    inspect.signature(feed_text).bind(payload, domain=domain)
                except (TypeError, ValueError):
                    report = await self._call(feed_text, payload)
                else:
                    report = await self._call(feed_text, payload, domain=domain)
            else:
                report = await self._call(
                    feed_text, payload, epochs=self.cfg.lesson_epochs, domain=domain)
        steps = getattr(report, "steps", None)
        if steps is not None:
            try:
                step_count = int(steps)
            except (TypeError, ValueError) as exc:
                raise BrainError(f"brain.feed_text returned an invalid optimizer-step count: {steps!r}") from exc
            if step_count < 1:
                raise NoLearningStep("brain.feed_text returned zero optimizer steps; lesson not counted")
        self.fed_bytes += nbytes
        self.fed_lessons += 1
        self._lessons_since_ckpt += 1
        cost = getattr(report, "mean_metabolic_cost", None)
        cost_note = f" | mean metabolic cost {float(cost):.4f}" if cost is not None else ""
        log("FEED", f"total fed: {self.fed_lessons} lessons / {self.fed_bytes:,} bytes{cost_note}", "cyan")

    async def maybe_checkpoint(self, force: bool = False) -> None:
        due = (self._lessons_since_ckpt >= self.cfg.ckpt_every_lessons
               or time.time() - self._last_ckpt >= self.cfg.ckpt_every_seconds)
        if not self._lessons_since_ckpt or not (force or due):
            return
        fn = self._find(self.SAVE_NAMES, allow_override=True)
        if fn is None:
            if not self._warned:
                log("CKPT", "no checkpoint method found on brain; set CHECKPOINT_METHOD in .env", "red")
                self._warned = True
            return
        try:
            async with self.lock:
                await self._call_with_checkpoint_path(fn)
            log("CKPT", f"saved via brain.{fn.__name__}() after {self._lessons_since_ckpt} lessons", "green")
            self._lessons_since_ckpt, self._last_ckpt = 0, time.time()
        except Exception as e:
            log("CKPT", f"checkpoint failed: {e}", "red")


class Tutor:
    def __init__(self, brain, cfg: Config, curriculum: Curriculum, enabled: set[str] | None = None):
        self.cfg, self.cur = cfg, curriculum
        self.enabled = {"text", "image"} if enabled is None else enabled
        self.flt = ContentFilter(cfg.extra_blocked, cfg.require_english)
        self.brain_errors = 0
        self.robots = RobotsPolicy(cfg.respect_robots)
        self.gateway = DuckDuckGoGateway(cfg)
        self.browser = BrowserFetcher()
        self.images = ImageExtractor()
        self.videos = VideoExtractor()
        self.bridge = BrainBridge(brain, cfg)
        self.learning_domains = [d.strip().strip("/") for d in cfg.learning_domains.split(",") if d.strip()]
        self.learning_domain_cursor = 0
        self.cyber_domain_cursor = 0
        self.puzzle_generator = RelationalPuzzleGenerator()

    async def _teach_relational_once(self) -> int:
        subject = self.cur.pick_subject()
        index = int(self.cur.state.get("relational_puzzle_index", 0))
        puzzle = self.puzzle_generator.generate(index, subject.phase)
        try:
            await self.bridge.feed(puzzle.training_text, domain=f"tutor:relational:{puzzle.family}")
        except NoLearningStep as exc:
            log("PUZZLE", f"no optimizer update; puzzle {index} was not counted: {exc}", "yellow")
            return 0
        self.cur.state["relational_puzzle_index"] = index + 1
        subject.current_topic = f"relational:{puzzle.family}"
        lesson_id = f"relational://phase-{subject.phase}/puzzle-{index}"
        self.cur.record(subject, lesson_id, len(puzzle.training_text.encode("utf-8")),
                        advance_foundation=False)
        model = getattr(self.bridge.brain, "model", None)
        cost = getattr(model, "last_metabolic_cost", None)
        if cost is not None:
            try:
                cost = float(cost.detach().float().item())
            except (AttributeError, TypeError, ValueError, RuntimeError):
                cost = None
        cost_text = f" | metabolic cost {cost:.4f}" if isinstance(cost, (float, int)) else ""
        log("PUZZLE", f"accepted {puzzle.family} lesson {index + 1}; answer={puzzle.answer}"
                      f"{cost_text}", "green")
        return 1

    @staticmethod
    def _cyber_host_allowed(url: str) -> bool:
        host = (urlparse(url).hostname or "").lower()
        return any(host == domain or host.endswith("." + domain) for domain in CYBER_ALLOWED_HOSTS)

    @staticmethod
    def _redirect_guard(flt: ContentFilter, original: str, final: str, cyber: bool = False) -> str | None:
        reason = flt.redirect_reason(original, final)
        if reason:
            return reason
        if cyber and not Tutor._cyber_host_allowed(final):
            return "cybersecurity lesson redirected outside approved training/reference sites"
        return None

    async def _lesson_from_hit(self, s: Subject, hit: Hit, cyber: bool = False) -> str | None:
        """Returns a full lesson payload, or None if rejected/failed/restricted."""
        try:
            if hit.kind in ("text", "image"):
                allowed, why = await self.robots.allowed(hit.link)
                if not allowed:
                    log("RESTRICTED", f"skipped {hit.link}: {why}", "yellow")
                    return None
            if hit.kind == "text":
                log("TEXT", f"fetching {hit.link}", "green")
                html = await self.browser.fetch_html(
                    hit.link, guard=lambda final: self._redirect_guard(self.flt, hit.link, final, cyber))
                title, body = TextExtractor.extract(html)
                wall = self.flt.restricted_reason(title, body)
                if wall:
                    raise RestrictedAccess(wall, ban_host=False)
            elif hit.kind == "image":
                log("IMAGE", f"OCR on {hit.link}", "green")
                title = hit.title
                body = await self.images.extract(
                    hit.link, guard=lambda final: self._redirect_guard(self.flt, hit.link, final, cyber))
            else:
                title, body = await self.videos.extract(hit.link)
            # Short, clear beginner lessons are valid; the old 60-word floor
            # disproportionately rejected alphabet, phonics, and word lessons.
            min_words = (25 if s.phase == 0 else 45) if hit.kind == "text" else 3
            keywords = s.phase_keywords.get(s.phase, s.keywords)
            ok, why = self.flt.text_ok(body, keywords, min_words=min_words)
            if not ok:
                log("FILTER", f"rejected {hit.kind} '{hit.title[:50]}': {why}", "red")
                return None
            if s.phase <= 4 and not foundation_topic_relevant(
                    s.current_topic, hit.title, hit.snippet, body):
                log("FILTER", f"rejected early-phase lesson '{hit.title[:50]}': "
                              f"it does not match current foundation topic '{s.current_topic}'", "yellow")
                return None
            return build_payload(s, hit.kind, hit, title, body, self.cfg.max_lesson_chars,
                                 self.cfg.ascii_only)
        except RestrictedAccess as e:
            ban = hit.kind != "video" and e.ban_host  # never ban a host on a fuzzy text match or one video
            if ban:
                self.flt.mark_restricted(hit.link)
            log("RESTRICTED", f"{hit.kind} {hit.link}: {e}; "
                              f"{'host skipped for this session' if ban else 'page skipped'}", "yellow")
            return None
        except Exception as e:
            if hit.kind == "video" and RESTRICTED_VIDEO_ERR.search(str(e)):
                log("RESTRICTED", f"video {hit.link}: {str(e)[:100]}; video skipped", "yellow")
                return None
            log("ERROR", f"{hit.kind} extraction failed for {hit.link}: {type(e).__name__}: {e}", "red")
            return None

    async def teach_once(self) -> int:
        if self.cfg.lesson_source == "relational":
            return await self._teach_relational_once()
        s = self.cur.pick_subject()
        accepted = 0
        # A single bad query or batch of blocked pages must not put the Tutor
        # into a long exponential sleep. Rotate through fresh beginner topics
        # and modalities before declaring this cycle empty.
        for attempt in range(3):
            # Guarantee two attempts to use the beginner resource list, then
            # a broad text-search fallback. The middle attempt can explore a
            # different enabled sensory mode.
            modality = "text" if attempt == 0 else self.cur.pick_modality(s, self.enabled)
            if attempt == 2:
                modality = "text"
            query, start = self.cur.next_query(s, modality)
            scoped_query = query
            cyber = s.phase == MAX_PHASE and CYBER_QUERY.search(query) is not None
            if cyber:
                modality = "text"
                # Keep ethical-hacking lessons in deliberately authorized labs
                # and standards sites. Never fall back to arbitrary targets.
            if cyber:
                domain = CYBER_SEARCH_DOMAINS[self.cyber_domain_cursor % len(CYBER_SEARCH_DOMAINS)]
                self.cyber_domain_cursor += 1
                scoped_query = f"site:{domain} {query}"
                log("SEARCH", f"cybersecurity source restricted to {domain}", "blue")
            use_preferred_site = (not cyber and s.phase <= 4 and modality == "text"
                                  and attempt < 2 and bool(self.learning_domains))
            if use_preferred_site:
                domain = self.learning_domains[self.learning_domain_cursor % len(self.learning_domains)]
                self.learning_domain_cursor += 1
                scoped_query = f"site:{domain} {query}"
                log("SEARCH", f"prioritizing beginner resource site {domain}", "blue")
            hits = await self.gateway.search(scoped_query, modality, start)
            self.cur.advance_cursor(s, modality, query, start)
            for hit in hits:
                if accepted >= self.cfg.hits_per_cycle:
                    break
                if hit.link in s.seen_urls:
                    continue
                if not self.flt.meta_ok(hit):
                    log("FILTER", f"blocked by metadata: {hit.link}", "red")
                    continue
                if cyber and not self._cyber_host_allowed(hit.link):
                    log("FILTER", f"cybersecurity result outside approved learning sites: {hit.link}", "yellow")
                    continue
                payload = await self._lesson_from_hit(s, hit, cyber=cyber)
                if not payload:
                    s.seen_urls = (s.seen_urls + [hit.link])[-3000:]
                    continue
                try:
                    await self.bridge.feed(payload, domain=f"tutor:{s.name}")
                except NoLearningStep as e:
                    self.brain_errors = 0
                    s.seen_urls = (s.seen_urls + [hit.link])[-3000:]
                    log("BRAIN", f"lesson skipped without quota credit: {e}", "yellow")
                    continue
                except Exception as e:
                    self.brain_errors += 1
                    s.seen_urls = (s.seen_urls + [hit.link])[-3000:]
                    log("BRAIN", f"feed_text raised {type(e).__name__}: {e} -> lesson skipped "
                                 f"({self.brain_errors}/5)\n{traceback.format_exc(limit=3)}", "red")
                    if self.brain_errors >= 5:
                        raise BrainError("brain.feed_text failed 5 times in a row; fix core.py "
                                         "(see tracebacks above) and restart. Progress is saved.") from e
                    continue
                self.brain_errors = 0
                self.cur.record(s, hit.link, len(payload.encode("utf-8")))
                accepted += 1
                # Phase 0 advances its ordered topic cursor on each accepted
                # lesson. Take at most one result for this query, then select
                # the next topic on the next search attempt instead of
                # crediting several pages about the old topic and skipping
                # foundations.
                if s.phase == 0:
                    break
            if accepted >= self.cfg.hits_per_cycle:
                break
        return accepted

    async def run(self) -> None:
        if self.cfg.lesson_source == "web":
            await self.browser.start()
        if self.cfg.resume_brain:
            await self.bridge.resume()
        failures = 0
        try:
            while True:
                try:
                    n = await self.teach_once()
                    failures = 0 if n else failures + 1
                    self.cur.save()
                    await self.bridge.maybe_checkpoint()
                    delay = self.cfg.loop_delay * random.uniform(0.8, 1.4)
                    if failures:
                        delay = min(300, delay * 2 ** min(failures, 6))
                        log("TUTOR", f"{failures} empty cycle(s); backing off {delay:.0f}s", "yellow")
                except (asyncio.CancelledError, BrainError):
                    raise
                except Exception as e:
                    failures += 1
                    delay = min(300, 10 * 2 ** min(failures, 5))
                    log("TUTOR", f"cycle error {type(e).__name__}: {e}; retry in {delay}s", "red")
                await asyncio.sleep(delay)
        finally:
            log("TUTOR", "shutting down: final save", "yellow")
            self.cur.save()
            await self.bridge.maybe_checkpoint(force=True)
            if self.cfg.lesson_source == "web":
                try:
                    await self.browser.close()
                except Exception:
                    pass


def preflight(brain) -> set[str]:
    """Verify the brain interface and which sensory modalities can actually work here."""
    if not callable(getattr(brain, "feed_text", None)):
        raise SystemExit("AutonomousBrain has no callable feed_text(text)")
    try:
        inspect.signature(brain.feed_text).bind("probe")
    except TypeError as e:
        raise SystemExit(f"feed_text must accept one positional text argument: {e}")
    enabled = {"text"}
    try:
        if pytesseract is None:
            raise RuntimeError("pytesseract not installed")
        ver = pytesseract.get_tesseract_version()
        enabled.add("image")
        log("PREFLIGHT", f"image OCR ready (Tesseract {ver})", "green")
    except Exception as e:
        log("PREFLIGHT", f"image OCR DISABLED: {type(e).__name__}: {e} "
                         f"(install Tesseract / set TESSERACT_CMD)", "red")
    vision_checkpoint = ROOT / "phase0_vision.pt"
    if vision_checkpoint.is_file():
        log("PREFLIGHT", f"local primitive vision available ({vision_checkpoint.name}); web image predictions are tentative", "green")
    else:
        log("PREFLIGHT", "local primitive vision not trained; images will use OCR and basic image statistics", "yellow")
    log("PREFLIGHT", "video DISABLED: no video host is approved by the source allowlist", "yellow")
    log("PREFLIGHT", f"active modalities: {sorted(enabled)}", "bold white")
    return enabled


async def run_tutor_loop(brain, cfg: Config, curriculum: Curriculum | None = None,
                         enabled: set[str] | None = None) -> None:
    cur = curriculum or Curriculum(cfg)
    cur.load()
    enabled = enabled or preflight(brain)
    log("TUTOR", "subjects: " + ", ".join(f"{s.name}(P{s.phase})" for s in cur.subjects), "magenta")
    await Tutor(brain, cfg, cur, enabled).run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run KAIN's continuous Tutor Bridge.")
    parser.add_argument("--preflight", action="store_true",
                        help="check the local Brain and available lesson extractors without searching the web")
    args = parser.parse_args()
    config = Config.from_env()
    log("BOOT", f"lesson source: {config.lesson_source}", "cyan")
    if config.lesson_source == "web" and DDGS is None:
        raise SystemExit("LESSON_SOURCE=web requires the optional ddgs package")
    try:
        with CheckpointLock(config.checkpoint_path):
            log("BOOT", "initializing AutonomousBrain from core.py", "bold white")
            the_brain = AutonomousBrain()
            if args.preflight:
                preflight(the_brain)
                if config.resume_brain:
                    asyncio.run(BrainBridge(the_brain, config).resume())
                else:
                    log("BRAIN", "checkpoint resume disabled; Tutor will start from fresh weights", "yellow")
                log("BOOT", "preflight complete; no tutor session started", "green")
                raise SystemExit(0)
            asyncio.run(run_tutor_loop(the_brain, config))
    except KeyboardInterrupt:
        log("BOOT", "stopped by user", "yellow")
    except CheckpointBusyError as err:
        log("FATAL", str(err), "bold red")
        sys.exit(2)
    except BrainError as err:
        log("FATAL", str(err), "bold red")
        sys.exit(1)
