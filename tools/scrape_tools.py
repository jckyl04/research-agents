import logging

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; ResearchBot/1.0; +https://github.com/research-agents)"
    )
}
_TIMEOUT = 10


def fetch_url_text(url: str, max_chars: int = 3000) -> str:
    """Fetch the plain-text body of a URL, truncated to max_chars.
    Returns an empty string on any error."""
    if not url or not url.startswith("http"):
        return ""
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=_TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove nav, script, style noise
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return text[:max_chars]
    except Exception as exc:
        logger.debug("Failed to fetch %s: %s", url, exc)
        return ""


def fetch_title_snippet(url: str) -> tuple[str, str]:
    """Return (title, snippet) for a URL. Returns ('', '') on failure."""
    if not url or not url.startswith("http"):
        return "", ""
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=_TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        title = ""
        if soup.title and soup.title.string:
            title = soup.title.string.strip()

        # Best-effort snippet from first non-empty paragraph
        snippet = ""
        for tag in soup.find_all(["p", "article", "section"]):
            text = tag.get_text(strip=True)
            if len(text) > 60:
                snippet = text[:300]
                break

        return title, snippet
    except Exception as exc:
        logger.debug("Failed to fetch title/snippet for %s: %s", url, exc)
        return "", ""
