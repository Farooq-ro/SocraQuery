"""Merge existing per-PDF retrieve_context calls for category-wide chat."""

from __future__ import annotations

from knowledgeEngine import CHAT_CONTEXT_CHARS


class CategoryKnowledge:
    """KnowledgeEngine-compatible facade over several already-stored PDFs.

    Does not rebuild hierarchies. Each member uses its own StructureStore.
    """

    def __init__(self, members: list[tuple[str, str, object]]):
        """members: (doc_id, filename, KnowledgeEngine)."""

        if not members:
            raise ValueError("CategoryKnowledge requires at least one document.")
        self.members = members

    def ensure_semantic_context(self):
        last = None
        for _doc_id, _filename, engine in self.members:
            if hasattr(engine, "ensure_semantic_context"):
                try:
                    last = engine.ensure_semantic_context()
                except Exception:
                    pass
        return last

    def retrieve_context(self, question):
        topics = []
        sections = []
        found = False
        budget = max(CHAT_CONTEXT_CHARS, CHAT_CONTEXT_CHARS * min(len(self.members), 3))

        for doc_id, filename, engine in self.members:
            label = str(filename or doc_id)
            try:
                context = engine.retrieve_context(question)
            except Exception:
                continue
            if not isinstance(context, dict):
                continue
            if context.get("found"):
                found = True
            content = str(context.get("content") or "").strip()
            if content:
                sections.append(f"SOURCE DOCUMENT: {label} ({doc_id})\n{content}")
            for item in context.get("topics") or []:
                if isinstance(item, dict):
                    topic = str(item.get("topic") or item.get("subtopic") or "").strip()
                else:
                    topic = str(item).strip()
                if not topic:
                    continue
                tagged = f"{label}: {topic}"
                if tagged not in {t.get("topic") for t in topics}:
                    topics.append(
                        {
                            "topic": tagged,
                            "subtopic": "",
                            "doc_id": doc_id,
                            "filename": label,
                        }
                    )

        merged = "\n\n".join(sections).strip()
        if len(merged) > budget:
            merged = merged[:budget].rsplit(" ", 1)[0]
        return {
            "found": found and bool(merged),
            "topics": topics,
            "content": merged,
        }
