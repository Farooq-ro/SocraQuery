from knowledgeEngine import KnowledgeEngine


def format_page_range(
    section=None,
    *,
    pages=None,
    start_page=None,
    end_page=None,
) -> str:
    """Format section page metadata for display (e.g. 'Pages 3 – 4')."""

    if section is not None:
        start_page = section.get("start_page", start_page)
        end_page = section.get("end_page", end_page)
        pages = section.get("pages", pages)

    if start_page is not None and end_page is not None:
        start = int(start_page)
        end = int(end_page)
        if start == end:
            return f"Page {start}"
        if start > end:
            start, end = end, start
        return f"Pages {start} – {end}"

    if pages:
        unique_pages = sorted({int(page) for page in pages if page is not None})
        if not unique_pages:
            return ""
        if len(unique_pages) == 1:
            return f"Page {unique_pages[0]}"
        return f"Pages {unique_pages[0]} – {unique_pages[-1]}"

    if start_page is not None:
        return f"Page {int(start_page)}"

    return ""


class StudyEngine:

    def __init__(self, knowledge_engine):

        self.engine = knowledge_engine

    # ---------------------------------------------
    # Study Card
    # ---------------------------------------------

    def get_topic_content_summary(self, topic):
        """Narrative summary of topic study material (not metadata card)."""

        if not self.engine.topic_exists(topic):
            return None
        return self.engine.summarise_topic_content(topic)

    def get_study_card(self, topic):

        summary = self.engine.get_topic_summary(topic)

        if summary is None:

            return None

        return {

            "topic": summary["topic"],

            "importance": summary["importance"],

            "difficulty": summary["difficulty"],

            "cluster": summary["cluster"],

            "pages": summary["pages"],

            "prerequisites": summary["prerequisites"],

            "subtopics": summary["subtopics"],

            "study_time": self.estimate_study_time(topic)

        }

    # ---------------------------------------------
    # Full Notes
    # ---------------------------------------------

    def get_full_notes(self, topic):

        return self.engine.get_content(topic)

    def get_study_section(self, topic):
        """Return the dual-mode section artifact for a topic, if loaded."""

        return self.engine.get_section(topic)

    def get_full_topic_content(self, topic):
        section = self.get_study_section(topic)
        if section is None:
            return self.get_full_notes(topic)
        return (
            section.get("full_topic_content")
            or section.get("content")
            or ""
        )

    def get_nested_subtopics(self, topic):
        section = self.get_study_section(topic)
        if section is None:
            return []
        return list(section.get("subtopics") or [])

    # ---------------------------------------------
    # Study Time Estimation
    # ---------------------------------------------

    def estimate_study_time(self, topic):

        notes = self.engine.get_content(topic)

        if not notes:
            return 0

        words = len(notes.split())

        # Base reading speed
        reading_minutes = words / 180

        # Add time for each subtopic
        subtopics = self.engine.get_subtopics(topic)

        reading_minutes += len(subtopics) * 0.5

        # Increase time for difficult topics
        difficulty = self.engine.get_difficulty(topic)

        if difficulty is not None:

            reading_minutes *= (1 + difficulty * 0.05)

        return max(1, round(reading_minutes))
    
    # ---------------------------------------------
    # Topic Overview
    # ---------------------------------------------

    def get_topic_overview(self, topic):

        if not self.engine.topic_exists(topic):

            return None

        return {

            "topic": topic,

            "importance":
                self.engine.get_importance(topic),

            "difficulty":
                self.engine.get_difficulty(topic),

            "cluster":
                self.engine.get_cluster(topic),

            "pages":
                self.engine.get_pages(topic),

            "subtopics":
                self.engine.get_subtopics(topic),

            "prerequisites":
                self.engine.get_prerequisites(topic),

            "related_topics":
                self.engine.get_related_topics(topic),

            "study_time":
                self.estimate_study_time(topic)

        }
    # ---------------------------------------------
    # Learning Path
    # ---------------------------------------------

    def get_learning_path(self):

        path = []

        visited = set()

        topics = self.engine.get_topics()

        while len(path) < len(topics):

            progress = False

            for topic in topics:

                if topic in visited:
                    continue

                prereq = self.engine.get_prerequisites(topic)

                if all(p in visited for p in prereq):

                    path.append(topic)

                    visited.add(topic)

                    progress = True

            if not progress:

                break

        # Fallback
        for topic in topics:

            if topic not in visited:

                path.append(topic)

        return path
    # ---------------------------------------------
    # Create Study Session
    # ---------------------------------------------

    def create_study_session(self, topics):

        session = []

        total_time = 0

        total_importance = 0

        total_difficulty = 0

        for topic in topics:

            if not self.engine.topic_exists(topic):
                continue

            overview = self.get_topic_overview(topic)

            session.append(overview)

            total_time += overview["study_time"]
            total_importance += overview["importance"]
            total_difficulty += overview["difficulty"]

        return {

            "topics": session,

            "total_topics": len(session),

            "estimated_time": total_time,

            "average_importance": round(
                total_importance / len(session), 2
            ) if session else 0,

            "average_difficulty": round(
                total_difficulty / len(session), 2
            ) if session else 0

        }

    # ---------------------------------------------
    # Session Statistics
    # ---------------------------------------------

    def get_session_statistics(self, topics):

        session = self.create_study_session(topics)

        if session["total_topics"] == 0:

            return {}

        highest_importance = max(

            session["topics"],

            key=lambda x: x["importance"]

        )

        hardest_topic = max(

            session["topics"],

            key=lambda x: x["difficulty"]

        )

        return {

            "topics": session["total_topics"],

            "estimated_time": session["estimated_time"],

            "average_importance": session["average_importance"],

            "average_difficulty": session["average_difficulty"],

            "highest_importance": highest_importance["topic"],

            "hardest_topic": hardest_topic["topic"]

        }
    # ---------------------------------------------
    # Create Study Plan
    # ---------------------------------------------

    def create_study_plan(self, minutes):

        learning_path = self.get_learning_path()

        selected_topics = []

        accumulated_time = 0

        for topic in learning_path:

            topic_time = self.estimate_study_time(topic)

            if accumulated_time + topic_time > minutes:
                break

            selected_topics.append(topic)

            accumulated_time += topic_time

        return self.create_study_session(
            selected_topics
        )

    # ---------------------------------------------
    # Review Topics
    # ---------------------------------------------

    def get_review_topics(self, limit=5):

        topics = []

        for topic in self.engine.get_topics():

            overview = self.get_topic_overview(topic)

            score = (
                overview["importance"] * 2
                +
                overview["difficulty"]
            )

            topics.append(

                (score, overview)

            )

        topics.sort(
            reverse=True,
            key=lambda x: x[0]
        )

        return [

            topic

            for _, topic in topics[:limit]

        ]

    # ---------------------------------------------
    # Recommended Topics
    # ---------------------------------------------

    def recommend_topics(self, limit=3):
        """Recommend study order from prerequisites, importance, and difficulty.

        Eligible topics are those whose document prerequisites are already
        recommended (or have none). Among eligible topics, prefer higher
        importance, then lower difficulty.
        """

        topics = self.engine.get_topics()
        overviews = []
        for topic in topics:
            overview = self.get_topic_overview(topic)
            if overview:
                overviews.append(overview)

        topic_set = {item["topic"] for item in overviews}
        visited = set()
        recommendations = []

        while len(recommendations) < limit and len(visited) < len(overviews):
            eligible = []
            for overview in overviews:
                if overview["topic"] in visited:
                    continue
                prereqs = overview.get("prerequisites") or []
                unmet = [
                    item for item in prereqs
                    if item in topic_set and item not in visited
                ]
                if unmet:
                    continue
                eligible.append(overview)

            if not eligible:
                break

            eligible.sort(
                key=lambda item: (
                    -(item.get("importance") or 0),
                    (item.get("difficulty") or 0),
                    item.get("topic") or "",
                )
            )
            chosen = eligible[0]
            recommendations.append(chosen)
            visited.add(chosen["topic"])

        return recommendations

    # ---------------------------------------------
    # Pretty Print Study Plan
    # ---------------------------------------------

    def print_study_plan(self, minutes):

        plan = self.create_study_plan(minutes)

        print("\n")

        print("=" * 60)

        print(f"{minutes} Minute Study Plan")

        print("=" * 60)

        for topic in plan["topics"]:

            print(

                f"{topic['topic']}"

                f" ({topic['study_time']} min)"

            )

        print("\n")

        print(
            f"Total Topics : {plan['total_topics']}"
        )

        print(
            f"Estimated Time : {plan['estimated_time']} min"
        )

        print(
            f"Average Difficulty : {plan['average_difficulty']}"
        )

        print(
            f"Average Importance : {plan['average_importance']}"
        )
    



if __name__ == "__main__":

    knowledge_engine = KnowledgeEngine()
    knowledge_engine.load()
    study = StudyEngine(knowledge_engine)

    topic = study.engine.get_topics()[0]

    print("\n")

    print("=" * 60)

    print("Study Card")

    print("=" * 60)

    print(

        study.get_study_card(topic)

    )

    print("\n")

    print("=" * 60)

    print("Estimated Study Time")

    print("=" * 60)

    print(

        study.estimate_study_time(topic),

        "minutes"

    )

    print("\n")

    print("=" * 60)

    print("Notes Preview")

    print("=" * 60)

    print(

        study.get_full_notes(topic)[:700]
    )
    print("\n")

    print("=" * 60)
    print("Topic Overview")
    print("=" * 60)

    print(

        study.get_topic_overview(topic)

    )

    print("\n")

    print("=" * 60)
    print("Learning Path")
    print("=" * 60)

    for t in study.get_learning_path():

        print("-", t)   
    print("\n")

    print("=" * 60)
    print("Study Session")
    print("=" * 60)

    learning_path = study.get_learning_path()

    session = study.create_study_session(
        learning_path[:3]
    )

    print(session)

    print("\n")

    print("=" * 60)
    print("Session Statistics")
    print("=" * 60)

    print(

        study.get_session_statistics(
            learning_path[:3]
        )

    )
    print("\n")

    print("=" * 60)
    print("Study Plan")
    print("=" * 60)

    plan = study.create_study_plan(45)

    print(plan)

    print("\n")

    print("=" * 60)
    print("Review Topics")
    print("=" * 60)

    print(

        study.get_review_topics()

    )

    print("\n")

    print("=" * 60)
    print("Recommended Topics")
    print("=" * 60)

    print(

        study.recommend_topics()

    )

    study.print_study_plan(45)
