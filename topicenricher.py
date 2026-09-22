from llm import generate
from llm_json_util import parse_llm_json_value


def _default_topic_metadata(topic_names):
    return [
        {
            "topic": name,
            "importance": 5,
            "difficulty": 5,
            "prerequisites": [],
        }
        for name in topic_names
    ]


def _category_by_topic(hierarchy):
    mapping = {}
    for item in hierarchy:
        topic = str(item.get("topic") or "").strip()
        category = str(item.get("category") or "").strip()
        if topic and category:
            mapping[topic] = category
    return mapping


def _attach_categories(topics, hierarchy):
    categories = _category_by_topic(hierarchy)
    if not categories:
        return topics
    enriched = []
    for item in topics:
        row = dict(item)
        topic = str(row.get("topic") or "").strip()
        if topic in categories:
            row["category"] = categories[topic]
        enriched.append(row)
    return enriched


def enrich_topics(hierarchy, *, use_llm=True):
    """Return importance, difficulty, and prerequisites for document topics."""
    topic_names = [
      str(item["topic"]).strip()
      for item in hierarchy
      if item.get("topic")
    ]
    if not use_llm:
        return _attach_categories(_default_topic_metadata(topic_names), hierarchy)
    topic_list = "\n".join(
      f"{index}. {topic}"
      for index, topic in enumerate(topic_names, 1)
  )
    prompt = f"""
You are given a list of topics extracted from a study document.

For EACH supplied topic:

1. Importance:

10 = foundational topic required to understand most of the document.

7–9 = major topic.

4–6 = important supporting topic.

1–3 = specialized or minor topic.

2. Difficulty:

10 = most conceptually difficult.

7–9 = advanced.

4–6 = intermediate.

1–3 = introductory.

3. Identify prerequisites ONLY from the supplied topics.

Rules:

- Use ONLY the supplied topics.
- Do NOT invent new topics.
- Do NOT use placeholders.
- A topic may have multiple prerequisites.
- A topic may have no prerequisites.
- Multiple topics may share the same importance or difficulty score.
- Preserve the exact topic names.

Return ONLY valid JSON like

{{
    "topics": [
        {{
            "topic": "EXACT SUPPLIED TOPIC",
            "importance": 1,
            "difficulty": 1,
            "prerequisites": []
        }}
    ]
}}

SUPPLIED TOPICS:

{topic_list}
"""
    response = generate(prompt)
    print(response)
    try:
        parsed = parse_llm_json_value(response, stage="Topic enrichment")
        topics = parsed["topics"] if isinstance(parsed, dict) else parsed
        if not isinstance(topics, list):
            raise ValueError("Topic enrichment: expected topics list")
        return _attach_categories(topics, hierarchy)
    except (ValueError, KeyError, TypeError):
        return _attach_categories(_default_topic_metadata(topic_names), hierarchy)
