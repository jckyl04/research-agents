import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Callable

from langchain_core.messages import HumanMessage

from config import MAX_SOURCE_CHARS
from models.state import (
    CompletedStep,
    Contradiction,
    Fact,
    FailureEvent,
    FactExtractionResponse,
    ResearchState,
)
from tools.scrape_tools import fetch_url_text

logger = logging.getLogger(__name__)

_BATCH_SIZE = 4


def make_extraction_node(llm) -> Callable[[ResearchState], dict]:
    def extraction_node(state: ResearchState) -> dict:
        start = time.time()

        plan = list(state.get("plan", []))
        running_step = next((s for s in plan if s.get("status") == "running"), None)
        if running_step is None:
            logger.warning("ExtractionAgent: no running step found.")
            return {}

        step_id = running_step["step_id"]
        question = state.get("research_question", "")

        try:
            sources = list(state.get("sources", []))
            unextracted = [s for s in sources if not s.get("extracted", False)]

            all_new_facts: list[Fact] = []
            all_new_contradictions: list[Contradiction] = []
            context_summary = state.get("context_summary", "")
            existing_facts = list(state.get("extracted_facts", []))

            batches = (
                [unextracted[i : i + _BATCH_SIZE] for i in range(0, len(unextracted), _BATCH_SIZE)]
                if len(unextracted) > _BATCH_SIZE
                else [unextracted]
            )

            processed_urls: set[str] = set()

            for batch_idx, batch in enumerate(batches):
                batch_facts: list[Fact] = []

                for source in batch:
                    url = source.get("url", "")
                    snippet = source.get("snippet", "")

                    full_text = fetch_url_text(url, max_chars=MAX_SOURCE_CHARS) if url else ""
                    text = full_text or snippet or ""
                    if not text:
                        continue

                    claims = _extract_claims(question, text, url, llm)
                    for claim in claims:
                        fact: Fact = {
                            "fact_id": str(uuid.uuid4()),
                            "claim": claim["claim"],
                            "source_url": url,
                            "confidence": claim["confidence"],
                            "confirmed_by": [],
                        }
                        batch_facts.append(fact)

                    if url:
                        processed_urls.add(url)

                contradictions = _cross_check(batch_facts, existing_facts + all_new_facts, llm)
                all_new_facts.extend(batch_facts)
                all_new_contradictions.extend(contradictions)
                existing_facts.extend(batch_facts)

                if len(batches) > 1 and batch_facts:
                    batch_summary = _summarize_batch(question, batch_facts, batch_idx, llm)
                    context_summary = (
                        context_summary + "\n\n" + batch_summary if context_summary else batch_summary
                    )

            for source in sources:
                if source.get("url", "") in processed_urls:
                    source["extracted"] = True

            running_step["status"] = "done"
            duration = time.time() - start
            summary = (
                f"Extracted {len(all_new_facts)} facts from {len(processed_urls)} sources. "
                f"Found {len(all_new_contradictions)} contradictions."
            )

            completed: CompletedStep = {
                "step_id": step_id,
                "agent": "extraction",
                "output_summary": summary,
                "tokens_used": 0,
                "duration_seconds": round(duration, 2),
            }

            updates: dict = {
                "extracted_facts": all_new_facts,
                "contradictions": all_new_contradictions,
                "completed_steps": [completed],
                "plan": plan,
            }
            if context_summary != state.get("context_summary", ""):
                updates["context_summary"] = context_summary

            return updates

        except Exception as exc:
            logger.error("ExtractionAgent error on step %s: %s", step_id, exc, exc_info=True)
            running_step["status"] = "failed"
            event: FailureEvent = {
                "step_id": step_id,
                "agent": "extraction",
                "error_type": "transient",
                "error_message": str(exc)[:500],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action_taken": "retry",
            }
            return {"failure_log": [event], "plan": plan}

    return extraction_node


def _extract_claims(question: str, text: str, source_url: str, llm) -> list[dict]:
    prompt = (
        f"Research question: {question}\n\n"
        f"Source URL: {source_url}\n"
        f"Source text (excerpt):\n{text}\n\n"
        "Extract all specific factual claims relevant to the research question. "
        "For each claim return: claim text, confidence (0-1), and a short supporting quote."
    )
    try:
        structured_llm = llm.with_structured_output(FactExtractionResponse)
        response: FactExtractionResponse = structured_llm.invoke([HumanMessage(content=prompt)])
        return [
            {
                "claim": c.claim,
                "confidence": c.confidence,
                "quote": c.supporting_quote,
            }
            for c in response.claims
        ]
    except Exception as exc:
        logger.warning("Claim extraction failed for %s: %s", source_url, exc)
        return []


def _cross_check(
    new_facts: list[Fact],
    existing_facts: list[Fact],
    llm,
) -> list[Contradiction]:
    if not new_facts or not existing_facts:
        return []

    contradictions: list[Contradiction] = []

    for new_fact in new_facts:
        for old_fact in existing_facts:
            if new_fact["source_url"] == old_fact["source_url"]:
                continue
            similarity = _simple_overlap(new_fact["claim"], old_fact["claim"])
            if similarity > 0.5:
                if old_fact["source_url"] not in new_fact["confirmed_by"]:
                    new_fact["confirmed_by"].append(old_fact["source_url"])
            elif _is_contradictory(new_fact["claim"], old_fact["claim"]):
                contradiction: Contradiction = {
                    "claim_a": new_fact["claim"],
                    "source_a": new_fact["source_url"],
                    "claim_b": old_fact["claim"],
                    "source_b": old_fact["source_url"],
                    "resolved": False,
                    "resolution_note": "",
                }
                contradictions.append(contradiction)

    return contradictions


def _summarize_batch(question: str, facts: list[Fact], batch_idx: int, llm) -> str:
    fact_lines = "\n".join(f"- {f['claim']}" for f in facts[:10])
    prompt = (
        f"Summarize these extracted facts for the research question '{question}' "
        f"(batch {batch_idx + 1}) in 2-3 sentences:\n{fact_lines}"
    )
    try:
        result = llm.invoke([HumanMessage(content=prompt)])
        return result.content.strip()
    except Exception:
        return f"Batch {batch_idx + 1}: extracted {len(facts)} facts."


def _simple_overlap(text_a: str, text_b: str) -> float:
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / max(len(words_a), len(words_b))


def _is_contradictory(claim_a: str, claim_b: str) -> bool:
    # Flags cases where claims have meaningful overlap but one uses negation
    negation_words = {"not", "never", "no", "contrary", "incorrect", "false", "unlike"}
    words_a = set(claim_a.lower().split())
    words_b = set(claim_b.lower().split())
    if _simple_overlap(claim_a, claim_b) < 0.3:
        return False
    return bool(words_a & negation_words) != bool(words_b & negation_words)
