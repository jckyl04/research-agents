import logging
import time
from datetime import datetime, timezone
from typing import Callable

from langchain_core.messages import HumanMessage

from config import MAX_SOURCE_CHARS, MAX_SOURCES, SEARCH_QUERIES_PER_STEP
from models.state import (
    CompletedStep,
    FailureEvent,
    RelevanceScores,
    ResearchState,
    SearchQueriesResponse,
    Source,
)
from tools.scrape_tools import fetch_title_snippet
from tools.search_tools import run_search_queries

logger = logging.getLogger(__name__)


def make_search_node(llm) -> Callable[[ResearchState], dict]:
    def search_node(state: ResearchState) -> dict:
        start = time.time()

        plan = list(state.get("plan", []))
        running_step = next((s for s in plan if s.get("status") == "running"), None)
        if running_step is None:
            logger.warning("SearchAgent: no running step found in plan.")
            return {}

        step_id = running_step["step_id"]
        instruction = running_step.get("instruction", "")
        question = state.get("research_question", "")

        try:
            queries = _generate_queries(question, instruction, llm)
            raw_results = run_search_queries(queries[:SEARCH_QUERIES_PER_STEP])

            enriched: list[dict] = []
            for r in raw_results:
                url = r.get("url", "")
                title = r.get("title", "")
                snippet = r.get("snippet", "")
                if url and (not title or not snippet):
                    fetched_title, fetched_snippet = fetch_title_snippet(url)
                    title = title or fetched_title
                    snippet = snippet or fetched_snippet
                if url or snippet:
                    enriched.append({"url": url, "title": title, "snippet": snippet})

            seen_urls: set[str] = set()
            unique: list[dict] = []
            for r in enriched:
                url = r.get("url", "")
                if url:
                    if url in seen_urls:
                        continue
                    seen_urls.add(url)
                unique.append(r)
            unique = unique[:20]

            scored = _score_relevance(question, unique, llm)
            scored.sort(key=lambda x: x.get("relevance_score", 0.0), reverse=True)
            top = scored[:MAX_SOURCES]

            new_sources: list[Source] = [
                {
                    "url": r.get("url", ""),
                    "title": r.get("title", ""),
                    "snippet": r.get("snippet", "")[:MAX_SOURCE_CHARS],
                    "relevance_score": r.get("relevance_score", 0.5),
                    "extracted": False,
                }
                for r in top
            ]

            running_step["status"] = "done"
            duration = time.time() - start
            summary = (
                f"Found {len(new_sources)} sources. "
                f"Top source: {new_sources[0]['title'] if new_sources else 'none'}. "
                f"Queries: {', '.join(queries[:2])}."
            )

            completed: CompletedStep = {
                "step_id": step_id,
                "agent": "search",
                "output_summary": summary,
                "tokens_used": 0,
                "duration_seconds": round(duration, 2),
            }

            return {
                "sources": new_sources,
                "completed_steps": [completed],
                "plan": plan,
            }

        except Exception as exc:
            logger.error("SearchAgent error on step %s: %s", step_id, exc, exc_info=True)
            running_step["status"] = "failed"
            event: FailureEvent = {
                "step_id": step_id,
                "agent": "search",
                "error_type": "transient",
                "error_message": str(exc)[:500],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action_taken": "retry",
            }
            return {"failure_log": [event], "plan": plan}

    return search_node


def _generate_queries(question: str, instruction: str, llm) -> list[str]:
    prompt = (
        f"Research question: {question}\n"
        f"Search instruction: {instruction}\n\n"
        f"Generate up to {SEARCH_QUERIES_PER_STEP} diverse DuckDuckGo search queries to gather "
        "relevant sources for this research question. Vary the angle, perspective, and keywords. "
        "Return only the queries, no explanation."
    )
    try:
        structured_llm = llm.with_structured_output(SearchQueriesResponse)
        response: SearchQueriesResponse = structured_llm.invoke([HumanMessage(content=prompt)])
        queries = [q.strip() for q in response.queries if q.strip()]
        return queries[:SEARCH_QUERIES_PER_STEP] if queries else [question]
    except Exception as exc:
        logger.warning("Query generation failed (%s); using raw question.", exc)
        return [question, f"{question} causes", f"{question} analysis"]


def _score_relevance(question: str, results: list[dict], llm) -> list[dict]:
    if not results:
        return results

    items = "\n".join(
        f"{i}. URL: {r.get('url', 'N/A')}\nTitle: {r.get('title', '')}\nSnippet: {r.get('snippet', '')[:300]}"
        for i, r in enumerate(results)
    )
    prompt = (
        f"Research question: {question}\n\n"
        f"Rate the relevance of each search result (0.0 to 1.0):\n{items}\n\n"
        "Return a RelevanceScores object with one entry per result in order."
    )
    try:
        structured_llm = llm.with_structured_output(RelevanceScores)
        response: RelevanceScores = structured_llm.invoke([HumanMessage(content=prompt)])
        scores_map = {s.url: s.score for s in response.scores}
        for r in results:
            r["relevance_score"] = scores_map.get(r.get("url", ""), 0.5)
    except Exception as exc:
        logger.warning("Relevance scoring failed (%s); defaulting to 0.5.", exc)
        for r in results:
            r["relevance_score"] = r.get("relevance_score", 0.5)

    return results
