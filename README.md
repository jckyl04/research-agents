# Research Agents

LangGraph pipeline that takes a research question and produces a sourced brief. Three agents run in sequence: one searches DuckDuckGo, one extracts and cross-checks facts from the pages it finds, and one writes the brief. State is checkpointed to SQLite after every step, so you can kill it and resume from where it left off.

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=sk-or-...
```

To use a different model:

```bash
export MODEL_NAME=openrouter/mistralai/mistral-7b-instruct:free
```

## Running

```bash
python main.py --question "What are the primary causes of the 2023 US banking crisis?"
```

Pass `--session-id` to name the run (makes it easier to resume):

```bash
python main.py \
  --question "What are the primary causes of the 2023 US banking crisis?" \
  --session-id banking-crisis-01
```

Output goes to stdout and is saved as `./output/{session-id}.md`.

## Resuming

Run the same command with the same `--session-id`. LangGraph picks up from the last checkpoint in `./runs/{session-id}.db`.

`Ctrl+C` exits cleanly — the checkpoint is written after every node, so nothing is lost.

## Architecture

```
START → orchestrator → router → search_node    ─┐
                             → extraction_node  ─┤→ orchestrator (loop)
                             → synthesis_node  ─┘
                             → END
```

The orchestrator runs before and after every agent. It generates the plan, tracks step completion, checks token pressure, and handles failures. Agents only touch their own slice of state and never crash the graph — errors get written to `failure_log` and the orchestrator decides what to do on the next pass.

## Design notes

- All state is a single `ResearchState` TypedDict. Every field is JSON-serializable so SQLite checkpointing is free.
- The synthesis agent never sees raw page text — only extracted facts (confidence ≥ 0.6) and the compressed context summary. This keeps the synthesis prompt small regardless of how many sources were crawled.
- Failures are classified: transient errors retry with backoff, malformed LLM output retries with a correction hint appended to the instruction, resource errors (404, blocked) skip the source and continue. Three consecutive failures on the same agent trigger a plan revision.
- State is compressed before each agent dispatch when serialized size crosses ~80k tokens: old completed steps are summarized and dropped, already-processed source snippets are cleared, near-duplicate facts are deduplicated with TF-IDF cosine similarity.
