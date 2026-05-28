import json
import logging
import time
from datetime import datetime, timezone

import requests
from langchain_core.messages import HumanMessage

from config import MIN_FACT_CONFIDENCE
from models.state import FailureEvent

logger = logging.getLogger(__name__)


def classify_error(error: Exception) -> str:
    error_str = str(error).lower()
    error_type = type(error).__name__

    if isinstance(error, (requests.Timeout, requests.ConnectionError)):
        return "transient"
    if any(kw in error_str for kw in ("timeout", "rate limit", "429", "503", "502")):
        return "transient"

    if isinstance(error, (json.JSONDecodeError, ValueError)) or any(
        kw in error_str for kw in ("parse", "validation", "invalid json", "pydantic")
    ):
        return "content"
    if "validationerror" in error_type.lower():
        return "content"

    if any(kw in error_str for kw in ("404", "403", "401", "blocked", "empty body", "empty response")):
        return "resource"
    if isinstance(error, requests.HTTPError):
        return "resource"

    if "plan_blocked" in error_str or "dependency" in error_str:
        return "plan_blocked"

    if "budget" in error_str or "max_steps" in error_str:
        return "budget"

    return "transient"


def handle_failure(state: dict, step_id: str, error: Exception) -> dict:
    error_type = classify_error(error)
    plan = list(state.get("plan", []))
    step = _find_step(plan, step_id)
    agent = step.get("agent", "unknown") if step else "unknown"

    action: str
    if error_type == "transient":
        retries = step.get("retries", 0) if step else 0
        if retries < 3:
            action = "retry"
            backoff = 2 ** retries
            logger.info("Transient error on %s, retry %d in %ds", step_id, retries + 1, backoff)
            time.sleep(backoff)
            if step:
                step["retries"] = retries + 1
                step["status"] = "pending"
        else:
            action = "skip"
            if step:
                step["status"] = "skipped"

    elif error_type == "content":
        retries = step.get("retries", 0) if step else 0
        if retries < 1:
            action = "retry"
            if step:
                step["retries"] = retries + 1
                step["status"] = "pending"
                step["instruction"] = (
                    step["instruction"]
                    + f"\n\n[CORRECTION HINT: previous attempt failed with: {error}. "
                    "Return valid JSON exactly matching the requested schema.]"
                )
        else:
            action = "skip"
            if step:
                step["status"] = "skipped"

    elif error_type == "resource":
        action = "skip"
        if step:
            step["status"] = "skipped"

    elif error_type == "plan_blocked":
        action = "replan"
        if step:
            step["status"] = "failed"

    elif error_type == "budget":
        action = "abort"
        if step:
            step["status"] = "failed"

    else:
        action = "retry"

    event: FailureEvent = {
        "step_id": step_id,
        "agent": agent,
        "error_type": error_type,
        "error_message": str(error)[:500],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action_taken": action,
    }

    updates: dict = {"failure_log": [event]}
    if step:
        updates["plan"] = plan

    return updates


def should_replan(state: dict) -> bool:
    # True if any step has been retried 3 times, or the same agent failed 3 times in a row
    failure_log = state.get("failure_log", [])
    plan = state.get("plan", [])

    for step in plan:
        if step.get("retries", 0) >= 3:
            return True

    if len(failure_log) >= 3:
        recent = failure_log[-3:]
        agents = [e.get("agent") for e in recent]
        if len(set(agents)) == 1 and all(
            e.get("action_taken") in ("retry", "skip") for e in recent
        ):
            return True

    return False


def force_complete(state: dict, llm, reason: str) -> dict:
    facts = [f for f in state.get("extracted_facts", []) if f.get("confidence", 0) >= MIN_FACT_CONFIDENCE]
    contradictions = [c for c in state.get("contradictions", []) if not c.get("resolved", False)]
    context_summary = state.get("context_summary", "")
    question = state.get("research_question", "")

    fact_lines = "\n".join(
        f"- {f['claim']} (source: {f['source_url']}, confidence: {f['confidence']:.2f})"
        for f in facts[:30]
    )
    contradiction_lines = "\n".join(
        f"- CONFLICT: '{c['claim_a']}' (source: {c['source_a']}) vs "
        f"'{c['claim_b']}' (source: {c['source_b']})"
        for c in contradictions[:10]
    )

    prompt = (
        f"Research question: {question}\n\n"
        f"NOTE: This research run was terminated early. Reason: {reason}\n\n"
        f"Background context:\n{context_summary}\n\n"
        f"Available facts:\n{fact_lines or 'No facts extracted.'}\n\n"
        f"Unresolved contradictions:\n{contradiction_lines or 'None.'}\n\n"
        "Write a 300-500 word partial research brief given only the information above. "
        "Start with a clear note that this brief is incomplete due to early termination."
    )

    brief = f"[INCOMPLETE - Run terminated: {reason}]\n\n"
    try:
        result = llm.invoke([HumanMessage(content=prompt)])
        brief += result.content.strip()
    except Exception as exc:
        brief += f"Unable to synthesize brief: {exc}\n\nAvailable facts:\n{fact_lines}"

    return {
        "draft_brief": brief,
        "final_brief": brief,
        "status": "complete",
    }


def _find_step(plan: list, step_id: str) -> dict | None:
    for step in plan:
        if step.get("step_id") == step_id:
            return step
    return None
