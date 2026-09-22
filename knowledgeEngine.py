from pathlib import Path
import re

from data_manager import EMBEDDINGS_FILENAME, DataManager
from semantic_context import DocumentSemanticSession, format_llm_document_context
from structure_store import STATUS_EMPTY, StructureStore

CHAT_RETRIEVAL_TOP_K = 4
CHAT_CONTEXT_CHARS = 4000
_CHAT_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
    "how", "does", "do", "did", "in", "of", "to", "for", "and", "or", "on",
    "at", "by", "with", "this", "that", "it", "its",
}


def _topic_key(topic):
    if topic is None:
        return None
    return str(topic).lower().strip()


def _subtopic_text(subtopic):
    if isinstance(subtopic, dict):
        return str(subtopic.get("text") or subtopic.get("subtopic") or "").strip()
    return str(subtopic or "").strip()


def _query_keywords(question):
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(question or "").lower())
        if len(token) > 1 and token not in _CHAT_STOPWORDS
    }


class KnowledgeEngine:

    def __init__(self, data_manager=None, semantic_session=None):

        self.dm = data_manager or DataManager()
        self.store = StructureStore(self.dm.data_directory)
        self.semantic_session = semantic_session or DocumentSemanticSession()

        # All loaded project data
        self.data = {}

        # Fast lookup tables
        self.lookup = {
            "sections": {},
            "topics": {},
            "hierarchy": {},
            "clusters": {},
            "subsections": {}
        }

        # Cached values
        self.topic_names = []
        self.total_pages = 0

        # Active structure ownership
        self.active_version = None
        self.active_pipeline = None
        self.structure_status = STATUS_EMPTY
        self.source_document = None

    # -------------------------------------------------
    # Semantic Context
    # -------------------------------------------------

    def attach_semantic_context(self, semantic_context, *, source_key=None):
        """Attach a pre-built semantic context for this document session."""

        key = source_key or self.source_document or "runtime"
        self.semantic_session.attach(semantic_context, source_key=key)

    def ensure_semantic_context(self):
        """Return the cached semantic context, loading from disk or building once."""

        if self.semantic_session.available:
            return self.semantic_session.get_context()

        embeddings_path = self.dm.get_path(EMBEDDINGS_FILENAME)
        if embeddings_path.exists():
            try:
                return self.semantic_session.load_from_file(embeddings_path)
            except Exception:
                pass

        source_pdf = self.store.get_source_pdf()
        if source_pdf and Path(source_pdf).is_file():
            try:
                return self.semantic_session.get_or_build(source_pdf)
            except Exception:
                return None
        return None

    def retrieve_semantic_results(self, query, *, top_k=CHAT_RETRIEVAL_TOP_K):
        context = self.semantic_session.get_context() if self.semantic_session.available else None
        if context is None:
            return []

        results = []
        try:
            results = context.search_lexical(query, top_k=max(top_k * 2, top_k))
        except (RuntimeError, ValueError, AttributeError):
            results = []

        if not results:
            try:
                results = context.search(query, top_k=max(top_k * 2, top_k))
            except (RuntimeError, ValueError):
                return []

        query_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", str(query).lower())
            if len(token) > 1 and token not in _CHAT_STOPWORDS
        }
        ranked = []
        for result in results:
            heading_tokens = {
                token
                for token in re.findall(r"[a-z0-9]+", str(result.heading_text or "").lower())
                if len(token) > 1
            }
            overlap = len(query_tokens & heading_tokens)
            ranked.append((result.similarity_score + 0.12 * overlap, result))
        ranked.sort(key=lambda item: (-item[0], item[1].document_start_order))
        top = [item[1] for item in ranked[:top_k]]
        return sorted(top, key=lambda item: (item.document_start_order, item.chunk_id))

    # -------------------------------------------------
    # Load Knowledge Base
    # -------------------------------------------------

    def load(self):

        print("Loading knowledge base...")

        self.data["sections"] = self.dm.load_json(
            "sections.json"
        )["sections"]
        
        self.data["subsections"] = self.dm.load_json(
            "subsections.json"
        )["subsections"]

        self.data["topics"] = self.dm.load_json(
            "topics.json"
        )["topics"]

        self.data["clusters"] = self.dm.load_json(
            "clusters.json"
        )

        self.data["hierarchy"] = self.dm.load_json(
            "resolved_hierarchy.json"
        )

        self.build_lookup_tables()

        # ---------------------------------------------
        # Cache frequently used values
        # ---------------------------------------------

        self.topic_names = [
            topic["topic"]
            for topic in self.data["topics"]
        ]

        pages = set()

        for section in self.data["sections"]:
            pages.update(section["pages"])

        self.total_pages = len(pages)

        self._sync_structure_metadata()
        try:
            self.ensure_semantic_context()
        except Exception:
            pass
        print("Knowledge base loaded.")

    def reload_active(self):
        """Reload the currently activated structure from disk."""

        self.semantic_session.clear()
        self.load()
        return self

    def _sync_structure_metadata(self):
        meta = self.store.load_meta()
        self.active_version = meta.get("active_version")
        self.active_pipeline = meta.get("pipeline")
        self.structure_status = meta.get("status") or STATUS_EMPTY
        self.source_document = meta.get("source_pdf")

    def set_structure_status(self, status):
        self.structure_status = status

    def get_structure_status(self):
        return self.structure_status

    def get_active_version(self):
        return self.active_version

    def get_active_pipeline(self):
        return self.active_pipeline

    def get_structure_info(self):
        meta = self.store.load_meta()
        info = {
            "active_version": self.active_version,
            "pipeline": self.active_pipeline,
            "status": self.structure_status,
            "source_document": self.source_document,
            "topic_count": len(self.topic_names),
        }
        if meta.get("outline_category_mode"):
            info["outline_category_mode"] = meta.get("outline_category_mode")
        if meta.get("outline_category_hint"):
            info["outline_category_hint"] = meta.get("outline_category_hint")
        return info

    def get_hierarchy_overview(self):
        """Return the active hierarchy for inspection / validation UI."""

        overview = []
        for topic in self.data.get("hierarchy", []):
            subtopics = []
            for subtopic in topic.get("subtopics", []):
                if isinstance(subtopic, dict):
                    subtopics.append(subtopic.get("text") or subtopic.get("subtopic") or "")
                else:
                    subtopics.append(str(subtopic))
            row = {
                "topic": topic.get("topic"),
                "subtopics": [item for item in subtopics if item],
                "pages": topic.get("pages") or self.get_pages(topic.get("topic")),
            }
            if topic.get("category"):
                row["category"] = topic.get("category")
            overview.append(row)
        return overview

    # -------------------------------------------------
    # Build Lookup Tables
    # -------------------------------------------------

    def build_lookup_tables(self):

        self.lookup["sections"] = {}

        for section in self.data["sections"]:
            key = _topic_key(section.get("topic"))
            if key:
                self.lookup["sections"][key] = section

        self.lookup["topics"] = {}

        for topic in self.data["topics"]:
            key = _topic_key(topic.get("topic"))
            if key:
                self.lookup["topics"][key] = topic

        self.lookup["hierarchy"] = {}

        for topic in self.data["hierarchy"]:
            key = _topic_key(topic.get("topic"))
            if key:
                self.lookup["hierarchy"][key] = topic

        self.lookup["clusters"] = {}

        for cluster in self.data["clusters"]:

            for topic in cluster.get("topics") or []:
                key = _topic_key(topic)
                if key:
                    self.lookup["clusters"][key] = cluster
                
        self.lookup["subsections"] = {}

        for subsection in self.data["subsections"]:
            key = _topic_key(subsection.get("topic"))
            if not key:
                continue
            if key not in self.lookup["subsections"]:
                self.lookup["subsections"][key] = []

            self.lookup["subsections"][key].append(subsection)

    # -------------------------------------------------
    # Topic List
    # -------------------------------------------------

    def get_topics(self):

        return self.topic_names

    # -------------------------------------------------
    # Section
    # -------------------------------------------------

    def get_section(self, topic):

        return self.lookup["sections"].get(
            _topic_key(topic)
        )

    # -------------------------------------------------
    # Topic Metadata
    # -------------------------------------------------

    def get_topic(self, topic):

        return self.lookup["topics"].get(
            _topic_key(topic)
        )

    # -------------------------------------------------
    # Hierarchy
    # -------------------------------------------------

    def get_hierarchy(self, topic):

        return self.lookup["hierarchy"].get(
            _topic_key(topic)
        )

    # -------------------------------------------------
    # Subtopics
    # -------------------------------------------------

    def get_subtopics(self, topic):

        hierarchy = self.get_hierarchy(topic)

        if hierarchy is None:
            return []

        return hierarchy["subtopics"]

    # -------------------------------------------------
    # Importance
    # -------------------------------------------------

    def get_importance(self, topic):

        data = self.get_topic(topic)

        if data is None:
            return None

        return data.get("importance")

    # -------------------------------------------------
    # Difficulty
    # -------------------------------------------------

    def get_difficulty(self, topic):

        data = self.get_topic(topic)

        if data is None:
            return None

        return data.get("difficulty")

    # -------------------------------------------------
    # Prerequisites
    # -------------------------------------------------

    def get_prerequisites(self, topic):

        data = self.get_topic(topic)

        if data is None:
            return []

        return data.get("prerequisites", [])

    # -------------------------------------------------
    # Cluster
    # -------------------------------------------------

    def get_cluster(self, topic):

        return self.lookup["clusters"].get(
            _topic_key(topic)
        )

    # -------------------------------------------------
    # Topic Exists
    # -------------------------------------------------

    def topic_exists(self, topic):

        if topic is None:
            return False

        return _topic_key(topic) in self.lookup["sections"]

    # -------------------------------------------------
    # Get Content
    # -------------------------------------------------

    def get_content(self, topic):

        section = self.get_section(topic)

        if section is None:
            return ""

        return section.get("content", "")

    # -------------------------------------------------
    # Get Pages
    # -------------------------------------------------

    def get_pages(self, topic):

        section = self.get_section(topic)

        if section is None:
            return []

        return section.get("pages", [])

    # -------------------------------------------------
    # Get Blocks
    # -------------------------------------------------

    def get_blocks(self, topic):

        section = self.get_section(topic)

        if section is None:
            return []

        return section.get("blocks", [])
    
    def get_subsection_content(self, topic):

        return self.lookup["subsections"].get(
            _topic_key(topic),
            []
        )
    
    # -------------------------------------------------
    # Search Topics
    # -------------------------------------------------

    def search_topic(self, query):

        if not query:
            return []

        query = query.lower().strip()

        matches = []

        for topic in self.topic_names:

            if query in topic.lower():

                matches.append(topic)

        return matches

    # -------------------------------------------------
    # Search Subtopics
    # -------------------------------------------------

    def search_subtopics(self, query):

        if not query:
            return []

        keywords = _query_keywords(query)
        if not keywords:
            return []

        results = []

        for hierarchy in self.data["hierarchy"]:

            topic = hierarchy["topic"]

            for subtopic in hierarchy.get("subtopics") or []:
                subtopic_text = _subtopic_text(subtopic)
                if not subtopic_text:
                    continue
                subtopic_lower = subtopic_text.lower()
                subtopic_tokens = set(re.findall(r"[a-z0-9]+", subtopic_lower))
                if keywords & subtopic_tokens or any(
                    keyword in subtopic_lower for keyword in keywords
                ):
                    results.append({
                        "topic": topic,
                        "subtopic": subtopic_text,
                    })

        return results

    # -------------------------------------------------
    # Search Content
    # -------------------------------------------------

    def search_content(self, query):

        if not query:
            return []

        query = query.lower().strip()

        matches = []

        for section in self.data["sections"]:

            content = section["content"].lower()

            if query in content:

                matches.append({

                    "topic": section["topic"],

                    "pages": section["pages"]

                })

        return matches
    
    def retrieve_context(self, question):
        results = self.retrieve_semantic_results(question, top_k=CHAT_RETRIEVAL_TOP_K)
        if results:
            content = format_llm_document_context(results)
            if len(content) > CHAT_CONTEXT_CHARS:
                content = content[:CHAT_CONTEXT_CHARS].rsplit(" ", 1)[0]
            return {
                "found": True,
                "topics": [
                    {
                        "topic": result.heading_text or "Retrieved context",
                        "subtopic": "",
                    }
                    for result in results
                ],
                "content": content,
            }

        return self._retrieve_context_fallback(question)

    def _retrieve_context_fallback(self, question):
        keywords = _query_keywords(question)
        if not keywords:
            return {
                "found": False,
                "topics": [],
                "content": "",
            }

        scored_topics = []
        for topic in self.topic_names:
            topic_lower = str(topic or "").lower()
            topic_tokens = set(re.findall(r"[a-z0-9]+", topic_lower))
            overlap = len(keywords & topic_tokens)
            if overlap or any(keyword in topic_lower for keyword in keywords):
                scored_topics.append((overlap, topic))

        if not scored_topics:
            return {
                "found": False,
                "topics": [],
                "content": "",
            }

        scored_topics.sort(key=lambda item: (-item[0], item[1]))
        topics = [topic for _, topic in scored_topics]

        content = []
        for topic in topics:
            section = self.get_content(topic)
            if section:
                content.append(section)

        return {
            "found": True,
            "topics": topics,
            "content": "\n\n".join(content),
        }
    
    # -------------------------------------------------
    # Related Topics
    # -------------------------------------------------

    def get_related_topics(self, topic):

        cluster = self.get_cluster(topic)

        if cluster is None:
            return []

        related = []

        topic_key = _topic_key(topic)
        for cluster_topic in cluster.get("topics") or []:
            cluster_key = _topic_key(cluster_topic)
            if cluster_key and cluster_key != topic_key:
                related.append(cluster_topic)

        return related

    # -------------------------------------------------
    # Statistics
    # -------------------------------------------------

    def stats(self):

        return {

            "topics": len(self.data["topics"]),

            "sections": len(self.data["sections"]),

            "clusters": len(self.data["clusters"]),

            "pages": self.total_pages

        }

    # -------------------------------------------------
    # Topic Summary
    # -------------------------------------------------

    def get_topic_summary(self, topic):

        metadata = self.get_topic(topic)

        hierarchy = self.get_hierarchy(topic)

        cluster = self.get_cluster(topic)

        section = self.get_section(topic)

        if section is None:
            return None

        return {

            "topic": topic,

            "importance": metadata.get("importance") if metadata else None,

            "difficulty": metadata.get("difficulty") if metadata else None,

            "prerequisites": metadata.get("prerequisites", []) if metadata else [],

            "cluster": cluster["cluster"] if cluster else None,

            "pages": section.get("pages", []),

            "subtopics": [
                _subtopic_text(sub)
                for sub in (hierarchy.get("subtopics") or [])
                if _subtopic_text(sub)
            ] if hierarchy else [],

            "content_length": len(section.get("content", ""))

        }

    def summarise_topic_content(self, topic):
        """Return a concise narrative summary for a topic (LLM when content is long)."""

        from topicsummary import NOT_FOUND_MESSAGE, summarise_topic_section

        section = self.get_section(topic)
        if section is None:
            return None

        block_ids = list(section.get("block_ids") or [])
        section_blocks = list(section.get("blocks") or [])
        if block_ids and section_blocks:
            try:
                context = self.ensure_semantic_context()
            except Exception:
                context = None
            if context is not None:
                try:
                    from summariser import generate_summary

                    text = generate_summary(
                        semantic_context=context,
                        blocks=section_blocks,
                        start_block_id=str(block_ids[0]),
                        end_block_id=str(block_ids[-1]),
                    )
                    if text and text.strip() and text.strip() != NOT_FOUND_MESSAGE:
                        return text.strip()
                except Exception:
                    pass

        text = summarise_topic_section(topic, section)
        if not text or text.strip() == NOT_FOUND_MESSAGE:
            return None
        return text.strip()

    # -------------------------------------------------
    # Pretty Print Topic
    # -------------------------------------------------

    def print_topic(self, topic):

        summary = self.get_topic_summary(topic)

        if summary is None:

            print("Topic not found.")

            return

        print("\n" + "=" * 60)

        print(summary["topic"])

        print("=" * 60)

        print(f"Importance     : {summary['importance']}")

        print(f"Difficulty     : {summary['difficulty']}")

        print(f"Cluster        : {summary['cluster']}")

        print(f"Pages          : {summary['pages']}")

        print(f"Prerequisites  : {summary['prerequisites']}")

        print(f"Subtopics      : {len(summary['subtopics'])}")

        print(f"Content Length : {summary['content_length']} characters")

# -------------------------------------------------
# Testing
# -------------------------------------------------

if __name__ == "__main__":

    engine = KnowledgeEngine()

    engine.load()

    print("\nAvailable Topics\n")

    for topic in engine.get_topics():

        print("-", topic)

    first_topic = engine.get_topics()[0]

    print("\n" + "=" * 60)

    print("Topic")

    print("=" * 60)

    print(engine.get_topic(first_topic))

    print("\n" + "=" * 60)

    print("Section")

    print("=" * 60)

    print(engine.get_section(first_topic))

    print("\n" + "=" * 60)

    print("Subtopics")

    print("=" * 60)

    print(engine.get_subtopics(first_topic))

    print("\n" + "=" * 60)

    print("Difficulty")

    print("=" * 60)

    print(engine.get_difficulty(first_topic))

    print("\n" + "=" * 60)

    print("Importance")

    print("=" * 60)

    print(engine.get_importance(first_topic))

    print("\n" + "=" * 60)

    print("Prerequisites")

    print("=" * 60)

    print(engine.get_prerequisites(first_topic))

    print("\n" + "=" * 60)

    print("Cluster")

    print("=" * 60)

    print(engine.get_cluster(first_topic))
    print("\n" + "=" * 60)
    print("Topic Exists")
    print("=" * 60)
    print(engine.topic_exists(first_topic))

    print("\n" + "=" * 60)
    print("Content")
    print("=" * 60)
    print(engine.get_content(first_topic)[:500])

    print("\n" + "=" * 60)
    print("Pages")
    print("=" * 60)
    print(engine.get_pages(first_topic))

    print("\n" + "=" * 60)
    print("Blocks")
    print("=" * 60)
    print(len(engine.get_blocks(first_topic)))
    
    print("\n" + "=" * 60)
    print("Search Topic")
    print("=" * 60)

    print(engine.search_topic("data"))

    print("\n" + "=" * 60)
    print("Search Subtopics")
    print("=" * 60)

    print(engine.search_subtopics("hadoop"))

    print("\n" + "=" * 60)
    print("Search Content")
    print("=" * 60)

    print(engine.search_content("analytics"))
    

    print("\n" + "=" * 60)

    print("Total Pages")

    print("=" * 60)

    print(engine.total_pages)
    
    
    
    print("\n" + "=" * 60)
    print("Related Topics")
    print("=" * 60)

    print(engine.get_related_topics(first_topic))

    print("\n" + "=" * 60)
    print("Statistics")
    print("=" * 60)

    print(engine.stats())

    print("\n" + "=" * 60)
    print("Topic Summary")
    print("=" * 60)

    print(engine.get_topic_summary(first_topic))

    print("\n" + "=" * 60)
    print("Pretty Print")
    print("=" * 60)

    engine.print_topic(first_topic)
