import functools
import json
import logging
from datetime import datetime, timezone

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from agents.extraction_agent import make_extraction_node
from agents.search_agent import make_search_node
from agents.synthesis_agent import make_synthesis_node
from config import MAX_STEPS
from memory.context_manager import ContextManager
from models.state import PlanResponse, PlanStep, ResearchState, RevisedPlanResponse
from recovery.failure_handler import force_complete, should_replan

logger = logging.getLogger(__name__)


# Fallback used when LLM plan generation fails
def _default_plan() -> list[PlanStep]:
    return [
        {
            "step_id": "search-1",
            "agent": "search",
            "instruction": "Search for primary sources covering the research question from multiple angles.",
            "depends_on": [],
            "status": "pending",
            "retries": 0,
        },
        {
            "step_id": "search-2",
            "agent": "search",
            "instruction": "Search for additional sources, focusing on data, statistics, and expert analysis.",
            "depends_on": [],
            "status": "pending",
            "retries": 0,
        },
        {
            "step_id": "extraction-1",
            "agent": "extraction",
            "instruction": "Extract and cross-check factual claims from all gathered sources.",
            "depends_on": ["search-1", "search-2"],
            "status": "pending",
            "retries": 0,
        },
        {
            "step_id": "extraction-2",
            "agent": "extraction",
            "instruction": "Deepen fact extraction, focusing on causality and evidence quality.",
            "depends_on": ["search-1", "search-2"],
            "status": "pending",
            "retries": 0,
        },
        {
            "step_id": "synthesis-1",
            "agent": "synthesis",
            "instruction": "Write the final research brief from the extracted facts.",
            "depends_on": ["extraction-1", "extraction-2"],
            "status": "pending",
            "retries": 0,
        },
    ]


def generate_initial_plan(research_question: str, llm) -> list[PlanStep]:
    prompt = (
        "You are a research orchestrator. Generate a step-by-step plan to answer:\n"
        f"{research_question}\n\n"
        "Available agents: search, extraction, synthesis.\n"
        "Rules:\n"
        "- Start with 2-3 search steps covering different angles of the question\n"
        "- Follow with 1-2 extraction steps that process the search results\n"
        "- End with 1 synthesis step\n"
        "- Each step must have a clear instruction and list dependencies by step_id\n"
        "- Return only a JSON array of PlanStep objects, no other text\n\n"
        "Each object must have: step_id, agent, instruction, depends_on (list of step_ids)"
    )
    try:
        structured_llm = llm.with_structured_output(PlanResponse)
        response: PlanResponse = structured_llm.invoke([HumanMessage(content=prompt)])
        steps: list[PlanStep] = [
            {
                "step_id": s.step_id,
                "agent": s.agent,
                "instruction": s.instruction,
                "depends_on": s.depends_on,
                "status": "pending",
                "retries": 0,
            }
            for s in response.steps
        ]
        if steps:
            logger.info("Generated initial plan with %d steps via LLM.", len(steps))
            return steps
    except Exception as exc:
        logger.warning("LLM plan generation failed (%s); using default plan.", exc)

    return _default_plan()


def plan_revision(state: dict, llm) -> list[PlanStep]:
    question = state.get("research_question", "")
    remaining = [s for s in state.get("plan", []) if s.get("status") not in ("done", "skipped")]
    failure_summary = "\n".join(
        f"- step {e['step_id']} ({e['agent']}): {e['error_type']} — {e['error_message']}"
        for e in state.get("failure_log", [])[-5:]
    )
    prompt = (
        f"Research question: {question}\n\n"
        f"Recent failures:\n{failure_summary}\n\n"
        f"Remaining plan steps: {json.dumps(remaining, indent=2)}\n\n"
        "The current plan is blocked by repeated failures. Revise the remaining steps to route "
        "around the failing agent where possible, or simplify the approach. "
        "Return a RevisedPlanResponse with updated steps and a brief revision_reason."
    )
    try:
        structured_llm = llm.with_structured_output(RevisedPlanResponse)
        response: RevisedPlanResponse = structured_llm.invoke([HumanMessage(content=prompt)])

        finished = [s for s in state.get("plan", []) if s.get("status") in ("done", "skipped")]
        revised_steps: list[PlanStep] = [
            {
                "step_id": s.step_id,
                "agent": s.agent,
                "instruction": s.instruction,
                "depends_on": s.depends_on,
                "status": "pending",
                "retries": 0,
            }
            for s in response.steps
        ]
        logger.info("Plan revised: %s", response.revision_reason)
        return finished + revised_steps
    except Exception as exc:
        logger.warning("Plan revision LLM call failed (%s); keeping existing plan.", exc)
        return list(state.get("plan", []))


def route_next(state: ResearchState) -> str:
    if state.get("status") in ("complete", "failed"):
        return END

    for step in state.get("plan", []):
        if step.get("status") == "running":
            agent = step.get("agent", "")
            if agent == "search":
                return "search_node"
            if agent == "extraction":
                return "extraction_node"
            if agent == "synthesis":
                return "synthesis_node"

    return END


def orchestrator_node(state: ResearchState, llm, ctx_mgr: ContextManager) -> dict:
    updates: dict = {}
    step_count = state.get("step_count", 0)

    if step_count > MAX_STEPS:
        logger.warning("Step budget exceeded (%d). Forcing completion.", step_count)
        return force_complete(state, llm, reason=f"step budget exceeded ({step_count} > {MAX_STEPS})")

    failure_log = state.get("failure_log", [])
    if failure_log:
        recent_failure = failure_log[-1]
        if recent_failure.get("action_taken") == "replan" or should_replan(state):
            new_plan = plan_revision(state, llm)
            updates["plan"] = new_plan
            updates["failure_log"] = [{
                "step_id": "orchestrator",
                "agent": "orchestrator",
                "error_type": "plan_revision",
                "error_message": "Triggered plan revision due to repeated failures.",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "action_taken": "replan",
            }]
            return updates

    if ctx_mgr.check_pressure(state):
        compression_updates = ctx_mgr.compress_state(state, llm)
        _apply_compression(state, compression_updates, updates)

    plan = list(state.get("plan", []))
    if not plan:
        plan = generate_initial_plan(state.get("research_question", ""), llm)
        updates["plan"] = plan

    done_ids = {s["step_id"] for s in plan if s.get("status") == "done"}
    next_step = None
    for step in plan:
        if step.get("status") == "pending":
            if all(dep in done_ids for dep in step.get("depends_on", [])):
                next_step = step
                break

    if next_step is None:
        all_done = all(s.get("status") in ("done", "skipped", "failed") for s in plan)
        if all_done:
            draft = state.get("draft_brief", "")
            if draft:
                updates["final_brief"] = draft
            updates["status"] = "complete"
            return updates
        return force_complete(state, llm, reason="all remaining plan steps are blocked")

    next_step["status"] = "running"
    updates["plan"] = plan
    updates["step_count"] = step_count + 1

    return updates


def _apply_compression(state: dict, compression_updates: dict, target: dict) -> None:
    # operator.add reducers can't shrink lists, so compressed replacements are
    # passed via private keys and applied here rather than returned directly.
    if "_compressed_completed_steps" in compression_updates:
        target["_replace_completed_steps"] = compression_updates.pop("_compressed_completed_steps")

    if "_compressed_sources" in compression_updates:
        target["_replace_sources"] = compression_updates.pop("_compressed_sources")

    if "_compressed_facts" in compression_updates:
        target["_replace_facts"] = compression_updates.pop("_compressed_facts")

    for k, v in compression_updates.items():
        if not k.startswith("_"):
            target[k] = v


def build_graph(llm, checkpointer=None):
    ctx_mgr = ContextManager()

    orch_fn = functools.partial(orchestrator_node, llm=llm, ctx_mgr=ctx_mgr)
    search_fn = make_search_node(llm)
    extraction_fn = make_extraction_node(llm)
    synthesis_fn = make_synthesis_node(llm)

    builder = StateGraph(ResearchState)
    builder.add_node("orchestrator", orch_fn)
    builder.add_node("search_node", search_fn)
    builder.add_node("extraction_node", extraction_fn)
    builder.add_node("synthesis_node", synthesis_fn)

    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges(
        "orchestrator",
        route_next,
        {
            "search_node": "search_node",
            "extraction_node": "extraction_node",
            "synthesis_node": "synthesis_node",
            END: END,
        },
    )
    builder.add_edge("search_node", "orchestrator")
    builder.add_edge("extraction_node", "orchestrator")
    builder.add_edge("synthesis_node", "orchestrator")

    return builder.compile(checkpointer=checkpointer)
