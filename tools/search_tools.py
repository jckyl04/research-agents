import logging

logger = logging.getLogger(__name__)


def run_search_queries(queries: list[str]) -> list[dict]:
    """Run up to SEARCH_QUERIES_PER_STEP DuckDuckGo queries and return
    deduplicated results as a list of {url, title, snippet} dicts."""
    from langchain_community.tools import DuckDuckGoSearchRun

    searcher = DuckDuckGoSearchRun()
    seen_urls: set[str] = set()
    results: list[dict] = []

    for query in queries:
        try:
            raw = searcher.invoke(query)
            # DuckDuckGoSearchRun returns a formatted string; parse it into records
            records = _parse_ddg_output(raw, query)
            for record in records:
                url = record.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    results.append(record)
        except Exception as exc:
            logger.warning("DuckDuckGo search failed for query %r: %s", query, exc)

    return results


def _parse_ddg_output(raw: str, query: str) -> list[dict]:
    """DuckDuckGoSearchRun returns a plain text block. We do a best-effort parse
    to extract URL/title/snippet triples. If parsing yields nothing we store the
    entire block as a single snippet with no URL so callers can still use it."""
    records: list[dict] = []

    # Try to split on blank-line-separated blocks
    blocks = [b.strip() for b in raw.split("\n\n") if b.strip()]
    for block in blocks:
        lines = block.splitlines()
        url = ""
        title = ""
        snippet_lines: list[str] = []
        for line in lines:
            if line.lower().startswith("link:") or line.lower().startswith("url:"):
                url = line.split(":", 1)[1].strip()
            elif line.lower().startswith("title:"):
                title = line.split(":", 1)[1].strip()
            else:
                snippet_lines.append(line)
        snippet = " ".join(snippet_lines).strip()

        # If we couldn't extract a URL, look for http in the line
        if not url:
            for line in lines:
                if "http" in line:
                    for token in line.split():
                        if token.startswith("http"):
                            url = token.strip(".,")
                            break
                    if url:
                        break

        if url or snippet:
            records.append(
                {
                    "url": url,
                    "title": title or query,
                    "snippet": snippet or raw[:300],
                }
            )

    if not records and raw.strip():
        records.append({"url": "", "title": query, "snippet": raw[:500]})

    return records
