"""Entry point for the multi-agent research system.

Usage:
    python main.py --question "Your research question" [--session-id my-run-01]
"""

import argparse
import logging
import os
import sys
import uuid

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-agent LangGraph research system",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--question",
        required=True,
        help='Research question, e.g. "What caused the 2023 US banking crisis?"',
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Session ID for resuming a previous run (UUID string). Generates one if omitted.",
    )
    return parser.parse_args()


def resume_or_start(graph, session_id: str, research_question: str) -> tuple[dict, dict | None]:
    """Return (config, initial_state_or_None).

    If a checkpoint exists for session_id, returns None as state (LangGraph
    resumes from the saved checkpoint). Otherwise returns the initial state.
    """
    from memory.checkpoint import checkpoint_exists
    from models.state import make_initial_state

    config = {"configurable": {"thread_id": session_id}}

    if checkpoint_exists(session_id):
        saved = graph.get_state(config)
        if saved and saved.values:
            logger.info("Resuming session %s from checkpoint.", session_id)
            return config, None

    logger.info("Starting fresh session %s.", session_id)
    return config, make_initial_state(session_id, research_question)


def print_progress(event: dict) -> None:
    """Print a one-line progress update for each completed node event."""
    for node_name, node_output in event.items():
        if not isinstance(node_output, dict):
            continue

        step_count = node_output.get("step_count", "?")
        completed = node_output.get("completed_steps", [])
        if completed:
            last = completed[-1]
            agent = last.get("agent", node_name)
            summary = last.get("output_summary", "")
            print(f"  [step {step_count}] {agent}: {summary}")
        elif node_name == "orchestrator":
            status = node_output.get("status", "")
            if status == "complete":
                print(f"  [orchestrator] Run complete.")
            plan = node_output.get("plan", [])
            if plan:
                running = [s for s in plan if s.get("status") == "running"]
                if running:
                    s = running[0]
                    print(f"  [orchestrator] Dispatching step {s['step_id']} to {s['agent']}: {s['instruction'][:80]}")


def print_state_summary(state_values: dict) -> None:
    print("\n── Current State Summary ──────────────────────────────────────────────")
    print(f"  Session : {state_values.get('session_id', 'N/A')}")
    print(f"  Status  : {state_values.get('status', 'N/A')}")
    print(f"  Steps   : {state_values.get('step_count', 0)}")
    print(f"  Sources : {len(state_values.get('sources', []))}")
    print(f"  Facts   : {len(state_values.get('extracted_facts', []))}")
    print(f"  Failures: {len(state_values.get('failure_log', []))}")
    plan = state_values.get("plan", [])
    done = sum(1 for s in plan if s.get("status") == "done")
    print(f"  Plan    : {done}/{len(plan)} steps done")
    print("────────────────────────────────────────────────────────────────────────")


def save_output(session_id: str, brief: str) -> str:
    from config import OUTPUT_DIR

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, f"{session_id}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# Research Brief — Session {session_id}\n\n")
        f.write(brief)
    return path


def main() -> None:
    args = parse_args()
    session_id = args.session_id or str(uuid.uuid4())[:8]
    question = args.question

    print(f"\nResearch Agents — Session: {session_id}")
    print(f"Question: {question}\n")

    # Bootstrap
    from config import get_llm, RUNS_DIR, OUTPUT_DIR
    from memory.checkpoint import get_checkpointer
    from orchestrator import build_graph

    os.makedirs(RUNS_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    llm = get_llm()
    checkpointer = get_checkpointer(session_id)
    graph = build_graph(llm, checkpointer=checkpointer)

    config, initial_state = resume_or_start(graph, session_id, question)

    final_state_values: dict = {}

    try:
        stream_input = initial_state if initial_state is not None else None
        print("── Running ─────────────────────────────────────────────────────────────")

        for event in graph.stream(stream_input, config, stream_mode="updates"):
            print_progress(event)
            # Track latest state values
            for _, node_output in event.items():
                if isinstance(node_output, dict):
                    final_state_values.update(node_output)

    except KeyboardInterrupt:
        print("\n\nInterrupted. Checkpoint saved — resume with the same --session-id.\n")
        # Try to get saved state for summary
        try:
            saved = graph.get_state(config)
            if saved and saved.values:
                print_state_summary(saved.values)
        except Exception:
            pass
        sys.exit(0)
    except Exception as exc:
        logger.error("Unhandled error: %s", exc, exc_info=True)
        sys.exit(1)

    # ── Completion ──
    try:
        final = graph.get_state(config)
        if final and final.values:
            final_state_values = final.values
    except Exception:
        pass

    print("\n── Complete ─────────────────────────────────────────────────────────────")
    print_state_summary(final_state_values)

    brief = final_state_values.get("final_brief") or final_state_values.get("draft_brief", "")
    if brief:
        path = save_output(session_id, brief)
        print(f"\nOutput saved to: {path}\n")
        print("── Final Brief ─────────────────────────────────────────────────────────")
        print(brief)
        print("────────────────────────────────────────────────────────────────────────")
    else:
        print("No brief was produced.")


if __name__ == "__main__":
    main()
