"""Small HTML search adapter with an explicit network permission gate."""

from __future__ import annotations

from html.parser import HTMLParser
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

from safety.permissions import ActionRequest, SafetyGate


class _ResultsParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.results: list[dict[str, str]] = []
        self.current: dict[str, str] | None = None
        self.capture = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        values = dict(attrs)
        classes = values.get("class", "")
        if tag == "a" and "result__a" in classes:
            self.current = {"title": "", "url": values.get("href", "")[:1000], "snippet": ""}
            self.capture = "title"
        elif "result__snippet" in classes and self.results:
            self.current = self.results[-1]
            self.capture = "snippet"

    def handle_data(self, data: str) -> None:
        if self.current is not None and self.capture:
            self.current[self.capture] += data

    def handle_endtag(self, tag: str) -> None:
        if self.current is not None and tag == "a" and self.capture == "title":
            self.results.append(self.current)
            self.current = None
            self.capture = ""
        elif self.current is not None and tag == "a" and self.capture == "snippet":
            self.current = None
            self.capture = ""


def search(query: str, gate: SafetyGate, allow_network: bool = False, limit: int = 5) -> list[dict[str, str]]:
    """Search DuckDuckGo when explicitly enabled; otherwise return a safe mock."""
    if not query.strip():
        return []
    gate.authorize(ActionRequest("web_search", "read", permission_level=0))
    if not allow_network:
        return [{"title": "Search mock mode", "snippet": "Enable network search in a user-controlled configuration to search the web.", "url": ""}]
    request = Request("https://html.duckduckgo.com/html/?q=" + quote_plus(query[:500]),
                      headers={"User-Agent": "Mozilla/5.0 KAIN_AI local prototype"})
    with urlopen(request, timeout=10) as response:
        page = response.read(1_000_000).decode("utf-8", errors="replace")
    parser = _ResultsParser()
    parser.feed(page)
    return parser.results[:max(1, min(limit, 10))]

