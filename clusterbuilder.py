import json

from llm import generate
from llm_json_util import parse_llm_json_value


def _default_clusters(topics):
    names = [item["topic"] for item in topics if item.get("topic")]
    return [
        {
            "cluster": "General",
            "description": "All document topics",
            "topics": names,
        }
    ]


def build_clusters(topics, *, use_llm=True):
    """Return learning clusters for enriched topic metadata."""
    if not use_llm:
        return _default_clusters(topics)

    prompt = f"""
You are building learning clusters for an adaptive study system.

Topics:
{json.dumps(topics, indent=2)}

Group topics into learning clusters.

Rules:

1. Topics with prerequisite relationships should usually appear in the same cluster.
2. Importance and difficulty should influence grouping.
3. A topic may belong to multiple clusters.
4. Do not invent new topics.
5. Return ONLY valid JSON.

Format:

[
  {{
    "cluster":"Cluster Name",
    "description":"Short description",
    "topics":["Topic1", "Topic2"]
  }}
]
"""
    response = generate(prompt)
    try:
        payload = parse_llm_json_value(response, stage="Cluster builder")
        if not isinstance(payload, list):
            raise ValueError("Cluster builder must return a JSON array")
        return payload
    except ValueError:
        return _default_clusters(topics)
