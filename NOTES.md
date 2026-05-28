# Notes

## What I focused on

Context management and failure recovery. Everything else is relatively straightforward — the interesting problems show up when a run goes long.

**Context compression** (`memory/context_manager.py`): The serialized state gets checked against an 80k-token threshold before every agent dispatch. When it crosses that, three things happen: completed steps older than the last 5 get summarized into `context_summary` and dropped, snippets from already-processed sources get cleared (just URL + title kept), and near-duplicate facts get deduplicated using TF-IDF cosine similarity at 0.85. It's not perfect but it prevents the state from growing unbounded across long runs.

**Failure handling** (`recovery/failure_handler.py`): Every exception gets classified into one of five buckets — transient (network/rate limit), content (bad LLM output), resource (404/blocked), plan_blocked (dependency deadlock), budget (step limit hit). Each has a different action: retry with backoff, retry with a correction hint injected into the step instruction, skip, replan, or force-complete. Agents never raise — they write a `FailureEvent` to state and return. The orchestrator reads the failure log on the next pass.

## Why these two

Both are failure modes that don't cause an obvious error. Context pressure quietly degrades LLM outputs before hitting a hard token limit. Unclassified failures in a retry loop just hammer the same step forever. By the time something visibly breaks, you've wasted a lot of API calls.

## Decisions I'm confident about

- **Typed state as the only communication channel.** Agents return partial dicts; LangGraph handles merging via reducers. Nothing shared between agents except the checkpoint. Makes resuming trivial.
- **SqliteSaver with no extra code.** LangGraph writes checkpoints automatically. Resume is just re-running the same command with the same session ID.
- **Synthesis sees only facts, not pages.** The synthesis prompt stays a predictable size. If it got raw scraped text the window would blow up after a few sources.
- **Agents never raise.** The graph doesn't crash on agent errors. All failures are observable in `failure_log`.

## What I cut

- **Embeddings for dedup.** TF-IDF is good enough for this. A vector store would be better but it's extra infrastructure and the benefit is marginal at research scale.
- **Knowledge graph.** Facts are a flat list with a `confirmed_by` field. A proper graph would let you traverse relationships but the brief format doesn't need it.
- **Parallel execution.** Search queries and extraction batches run sequentially. Async would be faster but the debug story gets harder and checkpoint attribution gets messier.
- **Deep scraping.** Text is capped at 3000 chars per URL. No pagination, no JS rendering, no PDFs.

## What's next

- Swap TF-IDF dedup for a FAISS index and retrieve facts by similarity to each section during synthesis, rather than dumping the whole list.
- Add a self-review step before synthesis: ask the LLM to flag facts that look wrong or out of scope before they go into the brief.
- Parallelize DuckDuckGo queries with asyncio — five queries per search step is the bottleneck right now.
- A simple web UI that tails the `failure_log` and `compression_log` in real time would make long runs a lot easier to watch.

## How I used coding tools

I used the cursor.ai for boilerplate and test.
