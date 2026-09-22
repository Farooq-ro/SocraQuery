import streamlit as st
import tempfile
import os
import traceback
from datetime import timedelta

from pipeline import DocumentProcessor
from pipeline_selector import PIPELINE_A, PIPELINE_B, PIPELINE_C
from knowledgeEngine import KnowledgeEngine
from studyengine import StudyEngine, format_page_range
from quiz_engine import QuizEngine
from chatEngine import (
    CHAT_LENGTH_MODES,
    DEFAULT_CHAT_LENGTH_MODE,
    ChatEngine,
    normalize_chat_length_mode,
)
from structure_manager import StructureManager
from structure_store import (
    STATUS_PENDING_VALIDATION,
    STATUS_READY,
    STATUS_REBUILDING,
)


# -------------------------------------------------
# Page Configuration
# -------------------------------------------------

st.set_page_config(
    page_title="SocraQuery",
    page_icon="📚",
    layout="wide"
)

st.title("📚 SocraQuery")
st.caption("AI-Powered Study Assistant")


# -------------------------------------------------
# Session State
# -------------------------------------------------

defaults = {
    "knowledge_loaded": False,
    "knowledge": None,
    "structure_manager": None,
    "study": None,
    "quiz": None,
    "quiz_answers": [],
    "chat": None,
    "chat_history": [],
    "current_quiz": None,
    "quiz_generated": False,
    "last_pipeline": None,
    "uploaded_pdf_path": None,
    "uploaded_file_id": None,
    "awaiting_pipeline_choice": False,
    "last_run_report": None,
    "processing_pipeline": None,
    "chat_length_mode": DEFAULT_CHAT_LENGTH_MODE,
}


for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def bind_engines(knowledge):
    """Point Study / Quiz / Chat at the single KnowledgeEngine instance."""

    st.session_state.knowledge = knowledge
    st.session_state.study = StudyEngine(knowledge)
    st.session_state.quiz = QuizEngine(knowledge)
    st.session_state.chat = ChatEngine(knowledge)
    st.session_state.chat_history = []
    st.session_state.knowledge_loaded = True


def try_restore_active_knowledge():
    """Load a previously processed document from the structure store."""

    if st.session_state.knowledge_loaded:
        return
    knowledge = KnowledgeEngine()
    if not knowledge.store.has_active_structure():
        return
    try:
        knowledge.load()
    except Exception:
        return
    bind_engines(knowledge)
    st.session_state.structure_manager = StructureManager(knowledge)
    st.session_state.last_pipeline = knowledge.get_active_pipeline()


def ensure_structure_manager():
    knowledge = st.session_state.knowledge
    if knowledge is None:
        return None
    manager = st.session_state.structure_manager
    if manager is None or manager.knowledge is not knowledge:
        manager = StructureManager(knowledge)
        st.session_state.structure_manager = manager
    return manager


def sync_structure_state():
    """Keep UI and engines aligned with the active structure store."""

    manager = ensure_structure_manager()
    if manager is None:
        return None
    meta = manager.poll_rebuild()
    # Engines already hold the knowledge reference; reload updates its data.
    return meta


def _hierarchy_groups(hierarchy):
    if not hierarchy:
        return []
    if hierarchy and isinstance(hierarchy[0], dict) and hierarchy[0].get("topics"):
        return [
            {"category": group.get("category"), "topics": group.get("topics") or []}
            for group in hierarchy
        ]
    if not any(item.get("category") for item in hierarchy if isinstance(item, dict)):
        return [{"category": None, "topics": hierarchy}]
    groups = []
    current = None
    bucket = []
    for item in hierarchy:
        cat = item.get("category") if isinstance(item, dict) else None
        if cat != current:
            if bucket:
                groups.append({"category": current, "topics": bucket})
            current = cat
            bucket = []
        bucket.append(item)
    if bucket:
        groups.append({"category": current, "topics": bucket})
    return groups


def render_hierarchy_preview(hierarchy):
    if not hierarchy:
        st.info("No hierarchy topics are available.")
        return

    groups = _hierarchy_groups(hierarchy)
    show_headers = any(group.get("category") for group in groups)
    for group in groups:
        if show_headers and group.get("category"):
            st.markdown(f"**{group['category']}**")
        for item in group.get("topics") or []:
            topic = item.get("topic", "Untitled")
            subtopics = item.get("subtopics") or []
            with st.expander(topic, expanded=False):
                if subtopics:
                    for subtopic in subtopics:
                        st.markdown(f"- {subtopic}")
                else:
                    st.caption("No subtopics")


def render_structure_status():
    knowledge = st.session_state.knowledge
    if knowledge is None:
        return

    meta = sync_structure_state() or {}
    status = meta.get("status") or knowledge.get_structure_status()
    version = meta.get("active_version")
    pipeline = meta.get("pipeline")
    manager = st.session_state.structure_manager

    st.sidebar.markdown("### Document Structure")
    st.sidebar.write(f"Status: `{status}`")
    if version is not None:
        st.sidebar.write(f"Active version: `v{version}`")
    if pipeline:
        st.sidebar.write(f"Source pipeline: `{pipeline}`")

    rebuild_error = manager.get_rebuild_error() if manager else None
    if rebuild_error:
        st.sidebar.error(f"Last rebuild failed: {rebuild_error}")

    if status == STATUS_REBUILDING:
        stage = manager.get_rebuild_stage() if manager else ""
        if stage:
            st.sidebar.info(f"Rebuilding with AI: {stage}")
        else:
            st.sidebar.info(
                "Rebuilding structure with AI. The current structure remains available."
            )

    if status == STATUS_PENDING_VALIDATION:
        st.sidebar.warning("Structure awaiting confirmation.")

    disabled = status == STATUS_REBUILDING or not st.session_state.knowledge_loaded
    if st.sidebar.button(
        "Rebuild Structure with AI",
        use_container_width=True,
        disabled=disabled,
    ):
        try:
            st.session_state.structure_manager.request_ai_rebuild(background=True)
            st.sidebar.info("AI rebuild started.")
            st.rerun()
        except Exception as exc:
            st.sidebar.error(str(exc))


@st.fragment(run_every=timedelta(seconds=3))
def watch_ai_rebuild():
    """Poll background rebuild completion and refresh the app when finished."""

    manager = st.session_state.get("structure_manager")
    if manager is None or not manager.is_rebuilding():
        return

    meta = manager.poll_rebuild()
    if meta.get("status") != STATUS_REBUILDING:
        st.session_state.pop("rebuild_notice", None)
        st.rerun()


def render_pipeline_a_validation():
    manager = ensure_structure_manager()
    if manager is None or not manager.validation_required():
        return False

    st.divider()
    st.subheader("Confirm Document Structure")
    st.write(
        "Pipeline A detected a reliable heading structure. "
        "Review the hierarchy below, then continue or rebuild with AI."
    )

    render_hierarchy_preview(manager.get_active_hierarchy())

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Continue with this structure", use_container_width=True):
            manager.accept_active_structure()
            st.success("Structure confirmed.")
            st.rerun()
    with col2:
        if st.button("Rebuild structure with AI", use_container_width=True):
            manager.request_ai_rebuild(background=True)
            st.info("AI rebuild started. You can keep using the current structure.")
            st.rerun()

    return True


PIPELINE_GATE_OPTIONS = [
    (PIPELINE_A, "Very Well Structured", "Pipeline A — outline + Python draft"),
    (PIPELINE_B, "Moderately Structured", "Pipeline B — snippet-guided LLM"),
    (PIPELINE_C, "Unstructured / Raw", "Pipeline C — embed / content inference"),
]


def _upload_file_identity(uploaded_file):
    return f"{uploaded_file.name}:{uploaded_file.size}"


def persist_uploaded_pdf(uploaded_file):
    """Save upload to a temp path and pause until the user picks a pipeline."""

    file_id = _upload_file_identity(uploaded_file)
    if st.session_state.get("uploaded_file_id") == file_id:
        return

    previous_path = st.session_state.get("uploaded_pdf_path")
    if previous_path and os.path.isfile(previous_path):
        try:
            os.remove(previous_path)
        except OSError:
            pass

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_pdf:
        temp_pdf.write(uploaded_file.getbuffer())
        st.session_state.uploaded_pdf_path = temp_pdf.name

    st.session_state.uploaded_file_id = file_id
    st.session_state.awaiting_pipeline_choice = True
    st.session_state.last_run_report = None
    st.session_state.processing_pipeline = None


def run_forced_pipeline(pipeline_code):
    """Run preprocessing with the user-selected pipeline."""

    pdf_path = st.session_state.get("uploaded_pdf_path")
    if not pdf_path or not os.path.isfile(pdf_path):
        st.error("Upload a PDF before choosing a pipeline.")
        return

    st.session_state.processing_pipeline = pipeline_code
    spinner_label = f"Processing document via Pipeline {pipeline_code}..."
    try:
        with st.spinner(spinner_label):
            processor = DocumentProcessor()
            result = processor.process(
                pdf_path,
                persist=False,
                forced_pipeline=pipeline_code,
                allow_fallback=True,
            )

            knowledge = KnowledgeEngine()
            manager = StructureManager(knowledge)
            ingest_info = manager.ingest(result, pdf_path)

            bind_engines(knowledge)
            st.session_state.structure_manager = manager
            st.session_state.last_pipeline = ingest_info["pipeline"]
            st.session_state.last_run_report = result.get("run_report")
            st.session_state.awaiting_pipeline_choice = False
            st.session_state.processing_pipeline = None

            used = ingest_info["pipeline"]
            if used != pipeline_code:
                st.warning(
                    f"Pipeline {pipeline_code} could not finish; "
                    f"Pipeline {used} was used instead."
                )
            elif used == PIPELINE_A:
                st.success(
                    "Document processed with Pipeline A. "
                    "Please review the detected structure below."
                )
            else:
                st.success(f"Document processed with Pipeline {used}.")
    except Exception as exc:
        st.session_state.processing_pipeline = None
        st.error(f"Processing failed:\n\n{exc}")
        traceback.print_exc()


def render_pipeline_run_report(report):
    if not report:
        return

    st.divider()
    st.subheader("Pipeline Run Report")

    cols = st.columns(4)
    cols[0].metric("Requested", report.get("requested_pipeline"))
    cols[1].metric("Used", report.get("used_pipeline"))
    cols[2].metric("Elapsed (ms)", report.get("elapsed_ms"))
    cols[3].metric("Headings", report.get("heading_count"))

    st.caption(
        f"Auto-detected reference pipeline: `{report.get('auto_selected_pipeline')}` | "
        f"Fell back: `{report.get('fell_back')}`"
    )

    usage_cols = st.columns(4)
    usage_cols[0].metric("LLM calls", report.get("generation_calls"))
    usage_cols[1].metric("Embed calls", report.get("embedding_calls"))
    usage_cols[2].metric("Eval tokens", report.get("eval_tokens"))
    usage_cols[3].metric("Prompt tokens", report.get("prompt_tokens"))

    st.write(
        f"Topics: **{report.get('topic_count')}** | "
        f"Subsections: **{report.get('subsection_count')}**"
    )

    profile = report.get("execution_profile") or {}
    if profile:
        with st.expander("Execution profile (pipeline-specific logic)", expanded=True):
            st.json(profile)

    validation = report.get("validation") or {}
    hierarchy_validation = validation.get("hierarchy") or {}
    coverage_validation = validation.get("coverage") or {}
    with st.expander("Validation", expanded=False):
        st.write("Hierarchy valid:", hierarchy_validation.get("valid"))
        if hierarchy_validation.get("errors"):
            st.error(hierarchy_validation["errors"])
        if hierarchy_validation.get("warnings"):
            st.warning(hierarchy_validation["warnings"])
        st.write("Coverage valid:", coverage_validation.get("valid"))
        if coverage_validation.get("errors"):
            st.error(coverage_validation["errors"])
        st.caption(
            f"Block coverage: {coverage_validation.get('coverage', '—')}"
        )

    debug_log = report.get("debug_log") or []
    if debug_log:
        with st.expander("Debug log", expanded=False):
            st.code("\n".join(debug_log), language="text")

    manager = ensure_structure_manager()
    if manager is not None:
        render_hierarchy_preview(manager.get_active_hierarchy())

    if st.button("Test with Different Pipeline", use_container_width=True):
        st.session_state.awaiting_pipeline_choice = True
        st.session_state.last_run_report = None
        st.rerun()


def render_structure_quality_gate():
    st.divider()
    st.subheader("Structure Quality Gate")
    st.write(
        "Choose how structured this document is. Processing starts only after you select a pipeline."
    )

    if st.session_state.processing_pipeline:
        st.info(
            f"Processing document via Pipeline {st.session_state.processing_pipeline}..."
        )

    columns = st.columns(3)
    for column, (pipeline_code, label, hint) in zip(columns, PIPELINE_GATE_OPTIONS):
        with column:
            st.caption(hint)
            if st.button(label, use_container_width=True, key=f"pipeline_gate_{pipeline_code}"):
                run_forced_pipeline(pipeline_code)


# -------------------------------------------------
# Upload Page
# -------------------------------------------------

def upload_page():

    st.header("📄 Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"]
    )

    if uploaded_file is not None:
        persist_uploaded_pdf(uploaded_file)
        st.success(f"Uploaded **{uploaded_file.name}**. Select a structure level below to begin processing.")

    pdf_path = st.session_state.get("uploaded_pdf_path")
    has_pending_upload = bool(
        pdf_path and os.path.isfile(pdf_path) and st.session_state.get("awaiting_pipeline_choice")
    )

    if has_pending_upload:
        render_structure_quality_gate()
    elif st.session_state.get("last_run_report"):
        render_pipeline_run_report(st.session_state.last_run_report)

    if st.session_state.knowledge_loaded and not has_pending_upload:
        render_pipeline_a_validation()


# -------------------------------------------------
# Study Page
# -------------------------------------------------

def study_page():

    st.header("📚 Study")
    sync_structure_state()

    study = st.session_state.study
    knowledge = st.session_state.knowledge

    topics = knowledge.get_topics()

    if not topics:
        st.warning("No topics available.")
        return

    recommended = study.recommend_topics(limit=1)
    default_topic = topics[0]
    if recommended:
        rec = recommended[0]
        default_topic = rec["topic"] if rec["topic"] in topics else topics[0]
        prereqs = rec.get("prerequisites") or []
        reason = (
            f"Highest importance among topics with no unmet prerequisites "
            f"(importance {rec.get('importance')}, difficulty {rec.get('difficulty')})"
        )
        if prereqs:
            reason += f". Prerequisites: {', '.join(prereqs)}"
        st.info(f"**Recommended start:** {rec['topic']}  \n{reason}")

    selected_topic = st.selectbox(
        "Select a topic",
        topics,
        index=topics.index(default_topic) if default_topic in topics else 0,
    )

    if not selected_topic:
        return

    study_card = study.get_study_card(selected_topic)
    section = study.get_study_section(selected_topic)

    if study_card is None:
        st.error("Unable to load study material.")
        return

    st.title(selected_topic)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Importance", study_card["importance"])

    with col2:
        st.metric("Difficulty", study_card["difficulty"])

    with col3:
        st.metric("Study Time", f'{study_card["study_time"]} min')

    page_label = format_page_range(section)
    if page_label:
        st.write("**Pages:**", page_label)

    if study_card["cluster"]:
        st.write("**Cluster:**", study_card["cluster"])

    if study_card["prerequisites"]:
        st.write(
            "**Prerequisites:**",
            ", ".join(study_card["prerequisites"])
        )

    st.divider()

    full_tab, subtopic_tab = st.tabs([
        "📖 Full Topic View",
        "🧩 Subtopic Deep-Dive",
    ])

    with full_tab:
        full_content = study.get_full_topic_content(selected_topic)
        if full_content:
            st.markdown(full_content)
        else:
            st.info("No notes available for this topic.")

    with subtopic_tab:
        nested_subtopics = study.get_nested_subtopics(selected_topic)

        if not nested_subtopics:
            flat_subsections = knowledge.get_subsection_content(selected_topic)
            if flat_subsections:
                nested_subtopics = [
                    {
                        "title": item.get("subtopic", "Untitled"),
                        "start_page": item.get("start_page"),
                        "content": item.get("content", ""),
                    }
                    for item in flat_subsections
                ]

        if not nested_subtopics:
            st.info("No subtopics available for deep-dive.")
        else:
            subtopic_titles = [
                item.get("title") or "Untitled"
                for item in nested_subtopics
            ]
            selected_subtopic = st.pills(
                "Select subtopic",
                subtopic_titles,
                selection_mode="single",
                default=subtopic_titles[0],
            )

            if selected_subtopic:
                active = next(
                    (
                        item
                        for item in nested_subtopics
                        if (item.get("title") or "Untitled") == selected_subtopic
                    ),
                    None,
                )
                if active:
                    subtopic_page = format_page_range(
                        start_page=active.get("start_page"),
                        end_page=active.get("end_page"),
                    )
                    with st.container(border=True):
                        st.markdown(f"### {active.get('title', 'Untitled')}")
                        if subtopic_page:
                            st.caption(subtopic_page)
                        content = active.get("content", "")
                        if content:
                            st.markdown(content)
                        else:
                            st.info("No content available for this subtopic.")


# -------------------------------------------------
# Quiz Page
# -------------------------------------------------

def quiz_page():

    st.header("📝 Quiz")
    sync_structure_state()

    quiz = st.session_state.quiz
    knowledge = st.session_state.knowledge

    topics = knowledge.get_topics()

    selected_topic = st.selectbox("Select Topic", topics)

    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])

    num_questions = st.selectbox("Number of Questions", [5, 10, 15, 20])

    if st.button("Generate Quiz", use_container_width=True):
        with st.spinner("Generating Quiz..."):
            try:
                st.session_state.quiz_generated = False
                st.session_state.current_quiz = None

                generated = quiz.generate_quiz(
                    [selected_topic],
                    questions=num_questions,
                    difficulty=difficulty
                )

                st.session_state.current_quiz = generated
                st.session_state.quiz_generated = True
                st.success("Quiz Generated!")

            except Exception as e:
                st.error(str(e))

    if (
        st.session_state.quiz_generated
        and st.session_state.current_quiz is not None
    ):
        quiz_data = st.session_state.current_quiz
        st.divider()
        st.subheader("Questions")

        for i, question in enumerate(quiz_data["questions"], start=1):
            st.markdown(f"### Question {i}")
            st.write(question["question"])
            st.radio(
                "Choose an answer",
                options=range(len(question["options"])),
                format_func=lambda x, q=question: q["options"][x],
                key=f"question_{i}"
            )
            st.divider()

        if st.button("Submit Quiz", use_container_width=True):
            user_answers = []
            for index in range(len(quiz_data["questions"])):
                user_answers.append(st.session_state[f"question_{index+1}"])

            result = quiz.grade_quiz(user_answers)

            st.divider()
            st.header("Results")
            st.write(f"Score: {result['score']} / {result['total']}")
            st.write(f"Percentage: {result['percentage']}%")
            st.divider()

            for index, item in enumerate(result["results"], start=1):
                st.subheader(f"Question {index}")
                st.write(item["question"])
                st.write(
                    "Your answer:",
                    quiz_data["questions"][index-1]["options"][item["user_answer"]]
                )
                st.write(
                    "Correct answer:",
                    quiz_data["questions"][index-1]["options"][item["correct_answer"]]
                )
                st.write("Explanation:", item["explanation"])
                st.divider()


# -------------------------------------------------
# Chat Page
# -------------------------------------------------

def chat_page():
    st.header("💬 Chat")
    sync_structure_state()

    chat = st.session_state.chat
    if chat is None:
        st.error("Chat is not available. Please upload and process a document first.")
        return

    if st.button("Clear chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()

    mode_ids = list(CHAT_LENGTH_MODES)
    current_mode = normalize_chat_length_mode(st.session_state.get("chat_length_mode"))
    st.radio(
        "Response length",
        options=mode_ids,
        index=mode_ids.index(current_mode),
        format_func=lambda key: (
            f"{CHAT_LENGTH_MODES[key]['label']} ({CHAT_LENGTH_MODES[key]['caption']})"
        ),
        horizontal=True,
        key="chat_length_mode",
    )

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about your study material...")
    if not prompt:
        return

    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(
                chat.chat_stream(
                    prompt,
                    history=st.session_state.chat_history[:-1],
                    mode=st.session_state.chat_length_mode,
                )
            )
            st.session_state.chat_history.append(
                {"role": "assistant", "content": str(answer or "")}
            )
        except Exception as exc:
            traceback.print_exc()
            st.error(f"Sorry, I couldn't generate an answer.\n\n{exc}")


# -------------------------------------------------
# Statistics Page
# -------------------------------------------------

def statistics_page():
    st.header("📊 Statistics")
    sync_structure_state()

    knowledge = st.session_state.knowledge
    info = knowledge.get_structure_info()
    st.write(info)
    st.info("Additional statistics coming soon.")


# -------------------------------------------------
# Knowledge Guard
# -------------------------------------------------

def require_knowledge(page_function):
    if not st.session_state.knowledge_loaded:
        st.warning("Please upload and process a document first.")
        return

    if st.session_state.knowledge.get_structure_status() == STATUS_PENDING_VALIDATION:
        st.info(
            "A detected structure is waiting for confirmation. "
            "You can continue studying, or confirm / rebuild it from Upload or the sidebar."
        )

    page_function()


# -------------------------------------------------
# Main Application
# -------------------------------------------------

def main():

    try_restore_active_knowledge()

    page = st.sidebar.radio(
        "Navigation",
        (
            "Upload",
            "Study",
            "Quiz",
            "Chat",
            "Statistics"
        )
    )

    if st.session_state.knowledge_loaded:
        watch_ai_rebuild()
        render_structure_status()

    pages = {
        "Upload": upload_page,
        "Study": study_page,
        "Quiz": quiz_page,
        "Chat": chat_page,
        "Statistics": statistics_page
    }

    if page == "Upload":
        pages[page]()
    else:
        require_knowledge(pages[page])


if __name__ == "__main__":
    main()
