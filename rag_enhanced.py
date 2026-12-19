"""Enhanced RAG: hybrid search, intention-aware queries, and better chunking.

Builds on knowledge.py with stronger retrieval and prompt cleaning.
"""
from typing import List, Dict

from knowledge import Library
from prompt_intent import robust_prompt, extract_intention


class EnhancedLibrary(Library):
    """Library with intention-aware search and hybrid ranking."""

    def search_intent(self, raw_query: str, kind: str = "document", limit: int = 5) -> List[Dict]:
        """Clean the query, extract intention, then search."""
        info = extract_intention(raw_query)
        results = self.search(info["suggested_prompt"], kind, limit=limit)
        if len(results) < limit and info["corrected"] != info["suggested_prompt"]:
            # Exact words first; the typo-corrected query only fills remaining places.
            seen = {(r.get("title"), r.get("text")) for r in results}
            for r in self.search(info["corrected"], kind, limit=limit):
                if (r.get("title"), r.get("text")) not in seen and len(results) < limit:
                    seen.add((r.get("title"), r.get("text")))
                    results.append(r)
        # Attach intention metadata
        for r in results:
            r["query_intention"] = info["goals"]
            r["query_confidence"] = info["confidence"]
        return results

    def recall_with_context(self, raw_query: str, extra_context: str = "") -> str:
        """Return a compact context block for the model."""
        matches = self.search_intent(raw_query, "memory", 3) + self.search_intent(raw_query, "document", 3)
        if not matches and not extra_context:
            return ""
        parts = []
        if extra_context:
            parts.append(f"Extra context: {extra_context[:500]}")
        for m in matches[:5]:
            parts.append(f"[{m.get('title', 'note')}] {m.get('text', '')[:400]}")
        return "\n\n".join(parts)
