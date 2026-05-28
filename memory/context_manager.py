import json
import logging
from datetime import datetime, timezone

import numpy as np
from langchain_core.messages import HumanMessage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import CONTEXT_PRESSURE_THRESHOLD_TOKENS

logger = logging.getLogger(__name__)


class ContextManager:
    def estimate_tokens(self, text: str) -> int:
        # rough estimate: word count * 1.3
        return int(len(text.split()) * 1.3)

    def check_pressure(self, state: dict) -> bool:
        try:
            serialized = json.dumps(state, default=str)
        except Exception:
            serialized = str(state)
        return self.estimate_tokens(serialized) > CONTEXT_PRESSURE_THRESHOLD_TOKENS

    def compress_state(self, state: dict, llm) -> dict:
        updates: dict = {}

        # Summarize completed_steps older than the last 5 into context_summary
        completed = list(state.get("completed_steps", []))
        old_steps = completed[:-5]
        recent_steps = completed[-5:]

        new_context_summary = state.get("context_summary", "")
        if old_steps:
            try:
                summaries = "\n".join(
                    f"- [{s['step_id']}] {s['agent']}: {s['output_summary']}"
                    for s in old_steps
                )
                result = llm.invoke([HumanMessage(
                    content=f"Summarize these completed research steps in 2-3 sentences:\n{summaries}"
                )])
                step_summary = result.content.strip()
                new_context_summary = (
                    new_context_summary + "\n\n" + step_summary if new_context_summary else step_summary
                )
                updates["context_summary"] = new_context_summary
                # operator.add reducers can't shrink lists, so we use a private key
                # and let orchestrator._apply_compression do the replacement.
                updates["_compressed_completed_steps"] = recent_steps
            except Exception as exc:
                logger.warning("Failed to summarize old steps during compression: %s", exc)

        # Drop snippets from sources that have already been extracted
        sources = list(state.get("sources", []))
        compressed_sources: list = []
        for s in sources:
            if s.get("extracted", False):
                compressed_sources.append({
                    "url": s.get("url", ""),
                    "title": s.get("title", ""),
                    "snippet": "",
                    "relevance_score": s.get("relevance_score", 0.0),
                    "extracted": True,
                })
            else:
                compressed_sources.append(s)
        updates["_compressed_sources"] = compressed_sources

        # Deduplicate facts with TF-IDF cosine similarity > 0.85
        facts = list(state.get("extracted_facts", []))
        deduped = _dedup_facts(facts)
        updates["_compressed_facts"] = deduped

        event = (
            f"[{datetime.now(timezone.utc).isoformat()}] "
            f"Compressed: {len(old_steps)} steps summarized, "
            f"{len(facts) - len(deduped)} duplicate facts removed."
        )
        updates["compression_log"] = [event]

        return updates


def _dedup_facts(facts: list[dict]) -> list[dict]:
    # Keep higher-confidence fact when two claims score > 0.85 cosine similarity
    if len(facts) < 2:
        return facts

    try:
        claims = [f.get("claim", "") for f in facts]
        vec = TfidfVectorizer(min_df=1, stop_words="english")
        tfidf = vec.fit_transform(claims)
        sim_matrix = cosine_similarity(tfidf)

        keep = set(range(len(facts)))
        for i in range(len(facts)):
            if i not in keep:
                continue
            for j in range(i + 1, len(facts)):
                if j not in keep:
                    continue
                if sim_matrix[i, j] > 0.85:
                    conf_i = facts[i].get("confidence", 0.0)
                    conf_j = facts[j].get("confidence", 0.0)
                    if conf_i >= conf_j:
                        keep.discard(j)
                    else:
                        keep.discard(i)
                        break

        return [facts[i] for i in sorted(keep)]

    except Exception as exc:
        logger.warning("TF-IDF dedup failed, returning original facts: %s", exc)
        return facts
