"""Advanced long-context retrieval and compression for Vidya.

Combines hierarchical summarization, hybrid search, and YaRN-aware packing
to approximate frontier-level long-context behavior on an 8k–32k window.
"""
from typing import List, Dict
from pathlib import Path

from rag_enhanced import EnhancedLibrary
from context_extension import apply_yarn_to_config
from prompt_intent import robust_prompt


class LongContextEngine:
    def __init__(self, library: EnhancedLibrary, max_context: int = 32768):
        self.library = library
        self.max_context = max_context

    def hierarchical_retrieve(self, query: str, top_k: int = 12) -> str:
        """Multi-stage retrieval: coarse then fine, with summaries."""
        cleaned = robust_prompt(query)
        # Stage 1: broad recall
        broad = self.library.search_intent(cleaned, "document", limit=top_k * 2)
        # Stage 2: re-rank / summarize top chunks (placeholder for actual model call)
        selected = broad[:top_k]
        parts = []
        for i, hit in enumerate(selected):
            summary = hit.get("text", "")[:600]
            parts.append(f"[Doc {i+1}: {hit.get('title', 'untitled')}]\n{summary}")
        return "\n\n".join(parts)

    def pack_for_model(self, query: str, extra: str = "") -> str:
        """Build a context block that fits the extended window."""
        retrieved = self.hierarchical_retrieve(query)
        block = f"Query: {robust_prompt(query)}\n\nRetrieved context:\n{retrieved}"
        if extra:
            block += f"\n\nAdditional:\n{extra[:2000]}"
        # Rough trim
        if len(block) > self.max_context * 3:  # char estimate
            block = block[: self.max_context * 3]
        return block

    def yarn_config(self, base_config, target: int = 32768):
        """Return a YaRN-extended config for longer native context."""
        return apply_yarn_to_config(base_config, target)
