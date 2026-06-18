"""Content utilities: HTML parsing, URL extraction, SSE encoding, formatting."""

import datetime as dt
import json
import re
import urllib.request
from html.parser import HTMLParser
from typing import Any


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._result: list[str] = []
        self._skip = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_lower = tag.lower()
        if tag_lower in ("script", "style"):
            self._skip = True
        if tag_lower in ("p", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr"):
            self._result.append("\n")
        if tag_lower == "td":
            self._result.append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_lower = tag.lower()
        if tag_lower in ("script", "style"):
            self._skip = False
        if tag_lower in ("p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "div"):
            self._result.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._result.append(data)

    def handle_entityref(self, name: str) -> None:
        if not self._skip:
            self._result.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if not self._skip:
            self._result.append(f"&#{name};")


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def encode_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_chunks(text: str, chunk_size: int = 32) -> list[str]:
    content = (text or "")
    if not content:
        return []
    return [content[i:i + chunk_size] for i in range(0, len(content), chunk_size)]


def html_to_text(html_str: str) -> str:
    stripper = _HTMLStripper()
    stripper.feed(html_str)
    text = "".join(stripper._result)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" +\n", "\n", text)
    text = re.sub(r"\n +", "\n", text)
    return text.strip()


_URL_PATTERN = re.compile(
    r"https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+"
    r"(?:/[-\w$.+!*'(),;:@&=?/~#%]*)?"
)


def extract_urls(text: str) -> list[str]:
    return list(set(_URL_PATTERN.findall(text)))


def fetch_url_text(url: str, timeout: int = 10) -> str | None:
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; GeekCatBot/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = resp.headers.get("Content-Type", "")
            if "text/html" not in content_type and "text/plain" not in content_type:
                return None
            raw = resp.read().decode("utf-8", errors="replace")
            text = html_to_text(raw)
            return text[:5000] if text else None
    except Exception:
        return None


def md_headings_to_html(text: str) -> str:
    lines = text.split("\n")
    result: list[str] = []
    h1_done = False
    for line in lines:
        stripped = line.strip()
        m = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if m:
            level = len(m.group(1))
            content = m.group(2).strip()
            if not h1_done:
                result.append(f"<h1>{content}</h1>")
                h1_done = True
            else:
                result.append(f"<h{level}>{content}</h{level}>")
        else:
            result.append(line)
    return "\n".join(result)


def detect_language(text: str) -> str:
    lower = text.lower()
    if any(c in lower for c in "äöüß"):
        return "de"
    if any(c in lower for c in "ñ"):
        return "es"
    de_words = {"und", "für", "die", "der", "das", "ist", "ein", "eine", "bitte", "sie", "ich", "du"}
    es_words = {"por", "para", "una", "con", "del", "las", "los", "más", "como", "este"}
    import re as re_mod
    de_count = sum(1 for w in de_words if re_mod.search(rf"\b{w}\b", lower))
    es_count = sum(1 for w in es_words if re_mod.search(rf"\b{w}\b", lower))
    if de_count > es_count:
        return "de"
    if es_count > de_count:
        return "es"
    return "en"
