import logging
import time
from datetime import datetime, timezone
from typing import Callable

from langchain_core.messages import HumanMessage

from config import MIN_FACT_CONFIDENCE
from models.state import CompletedStep, FailureEvent, ResearchState

logger = logging.getLogger(__name__)


def make_synthesis_node(llm) -> Callable[[ResearchState], dict]:
    def synthesis_node(state: ResearchState) -> dict:
        start = time.time()

        plan = list(state.get("plan", []))
        running_step = next((s for s in plan if s.get("status") == "running"), None)
        if running_step is None:
            logger.warning("SynthesisAgent: no running step found.")
            return {}

        step_id = running_step["step_id"]
        question = state.get("research_question", "")

        try:
            facts = [
                f for f in state.get("extracted_facts", [])
                if f.get("confidence", 0.0) >= MIN_FACT_CONFIDENCE
            ]
            contradictions = [
                c for c in state.get("contradictions", [])
                if not c.get("resolved", False)
            ]
            context_summary = state.get("context_summary", "")
            existing_draft = state.get("draft_brief", "")

            brief = _write_brief(question, facts, contradictions, context_summary, existing_draft, llm)

            running_step["status"] = "done"
            duration = time.time() - start
            mode = "revised" if existing_draft else "written"
            summary = f"Brief {mode} ({len(brief.split())} words) covering {len(facts)} facts."

            completed: CompletedStep = {
                "step_id": step_id,
                "agent": "synthesis",
                "output_summary": summary,
                "tokens_used": 0,
                "duration_seconds": round(duration, 2),
            }

            return {
                "draft_brief": brief,
                "completed_steps": [completed],
                "plan": plan,
            }

        except Exception as exc:
            logger.error("SynthesisAgent error on step %s: %s", step_id, exc, exc_info=True)
            running_step["status"] = "failed"
            event: FailureEvent = {
                "step_id": step_id,
                "agent": "synthesis",
                "error_type": "content",
                "error_message": str(exc)[:500],
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action_taken": "retry",
            }
            return {"failure_log": [event], "plan": plan}

    return synthesis_node


def _write_brief(
    question: str,
    facts: list[dict],
    contradictions: list[dict],
    context_summary: str,
    existing_draft: str,
    llm,
) -> str:
    fact_lines = "\n".join(
        f"- [{f.get('confidence', 0):.2f}] {f['claim']} "
        f"(source: {f.get('source_url', 'unknown')})"
        + (
            f" — corroborated by: {', '.join(f['confirmed_by'][:2])}"
            if f.get("confirmed_by")
            else ""
        )
        for f in facts[:40]
    )

    contradiction_lines = "\n".join(
        f"- CONFLICT: '{c['claim_a']}' (from {c['source_a']}) vs "
        f"'{c['claim_b']}' (from {c['source_b']})"
        for c in contradictions[:10]
    )

    if existing_draft:
        mode_instruction = (
            "You are revising an existing research brief. Keep sections that remain accurate "
            "and update or expand them with the new information below. Do not rewrite from scratch.\n\n"
            f"Existing draft:\n{existing_draft}\n\n"
        )
    else:
        mode_instruction = ""

    prompt = (
        f"{mode_instruction}"
        f"Research question: {question}\n\n"
        f"Background context:\n{context_summary or 'No additional context.'}\n\n"
        f"Verified facts (confidence ≥ {MIN_FACT_CONFIDENCE}):\n"
        f"{fact_lines or 'No facts extracted.'}\n\n"
        f"Unresolved contradictions:\n{contradiction_lines or 'None.'}\n\n"
        "Write a 600-800 word research brief with the following structure:\n"
        "1. Executive Summary (2-3 sentences)\n"
        "2. Key Findings (bullet each fact with source attribution)\n"
        "3. Unresolved Questions (note contradictions explicitly; omit if none)\n"
        "4. Confidence Assessment (note overall confidence level and key caveats)\n\n"
        "Do not invent facts not in the provided list. Cite sources inline."
    )

    result = llm.invoke([HumanMessage(content=prompt)])
    return result.content.strip()
