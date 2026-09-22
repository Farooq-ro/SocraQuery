"""Document-grounded RAG chat orchestration for SocraQuery."""

from llm import LLMGenerationError, generate, generate_stream

NOT_FOUND_MESSAGE = "The uploaded PDF does not contain enough information to answer this."
PDF_SECTION_HEADING = "### From the PDF"
GENERAL_SECTION_HEADING = "### General information (not from the PDF)"
GENERAL_DISCLAIMER = (
    "The following is general information from the language model's training data, "
    "not from the uploaded PDF."
)
MAX_HISTORY_TURNS = 2
MAX_HISTORY_MESSAGES = MAX_HISTORY_TURNS * 2
MAX_CONTEXT_CHARS = 2800
DEFAULT_CHAT_LENGTH_MODE = "standard"
CHAT_LENGTH_MODES = {
    "concise": {
        "label": "Concise",
        "caption": "About 225 words",
        "num_predict": 300,
    },
    "standard": {
        "label": "Standard",
        "caption": "About 450 words",
        "num_predict": 600,
    },
    "unconstrained": {
        "label": "Unconstrained",
        "caption": "No length cap",
        "num_predict": None,
    },
}


def normalize_chat_length_mode(mode=None):
    if mode in CHAT_LENGTH_MODES:
        return mode
    return DEFAULT_CHAT_LENGTH_MODE


def generation_options_for_mode(mode=None, num_predict=None):
    selected = normalize_chat_length_mode(mode)
    options = {"temperature": 0.2}
    cap = CHAT_LENGTH_MODES[selected]["num_predict"]
    if num_predict is not None:
        options["num_predict"] = int(num_predict)
    elif cap is not None:
        options["num_predict"] = cap
    return options


def requests_external_knowledge(question) -> bool:
    """True when the user explicitly asks for knowledge beyond the PDF."""

    text = str(question or "").lower()
    if not text.strip():
        return False
    triggers = (
        "general knowledge",
        "general information",
        "apart from the pdf",
        "apart from the document",
        "outside the pdf",
        "outside the document",
        "beyond the pdf",
        "beyond the document",
        "not from the pdf",
        "not in the pdf",
        "external information",
        "external knowledge",
        "from your training",
        "your training data",
        "additional examples",
        "more examples",
        "other examples",
        "besides the pdf",
        "besides the document",
        "in addition to the pdf",
        "in addition to the document",
        "using your knowledge",
        "from the internet",
        "world knowledge",
    )
    return any(trigger in text for trigger in triggers)


def _retrieval_labels(context) -> list[str]:
    labels = []
    for item in (context or {}).get("topics") or []:
        if isinstance(item, dict):
            label = str(item.get("topic") or item.get("subtopic") or "").strip()
        else:
            label = str(item).strip()
        if label and label not in labels:
            labels.append(label)
    return labels


def _general_section_rules(question) -> str:
    if requests_external_knowledge(question):
        return f"""
{GENERAL_SECTION_HEADING}

The student EXPLICITLY asked for general knowledge / extra examples beyond the PDF.
Do NOT write "Not needed - the PDF covers this question."
First write:
"{GENERAL_DISCLAIMER}"
Then answer that external request fully from your training data.
Follow any formatting they asked for (separate lines, numbered list, bullets, etc.).
""".strip()

    return f"""
{GENERAL_SECTION_HEADING}

If DOCUMENT CONTEXT fully answers the question AND the student did not ask for
external/general knowledge, write exactly:
"Not needed - the PDF covers this question."

If the PDF is missing, incomplete, too thin, OR the student asked for extra
examples/general knowledge beyond the PDF, first write:
"{GENERAL_DISCLAIMER}"
Then add helpful general background from your training data. Never mix that
background into the From the PDF section.
""".strip()


class ChatEngine:
    """
    Handles conversations with the user.

    Responsibilities:
    - Retrieve relevant passages from the processed PDF (RAG)
    - Generate a tutor-style answer that understands the question
    - Keep PDF-grounded text separate from any model training knowledge
    """

    def __init__(self, knowledge_engine):
        if knowledge_engine is None:
            raise ValueError(
                "ChatEngine requires a KnowledgeEngine instance supplied by the application."
            )
        self.engine = knowledge_engine
        self.last_retrieval = []

    def ensure_semantic_context(self):
        """Load persisted embeddings built during PDF processing."""

        return self.engine.ensure_semantic_context()

    def chat(self, question, history=None, mode=None, num_predict=None):
        """Answer one question with RAG generation."""

        prompt, context = self._prepare_turn(question, history=history, mode=mode)
        try:
            response = generate(
                prompt,
                options=generation_options_for_mode(mode, num_predict=num_predict),
            )
        except LLMGenerationError:
            return self._fallback_answer(context)

        return self.parse_response(response, context=context)

    def chat_stream(self, question, history=None, mode=None, num_predict=None):
        """Yield answer text as the model generates it."""

        prompt, context = self._prepare_turn(question, history=history, mode=mode)
        try:
            yielded = False
            for piece in generate_stream(
                prompt,
                options=generation_options_for_mode(mode, num_predict=num_predict),
            ):
                yielded = True
                yield piece
            if not yielded:
                yield self._fallback_answer(context)
        except LLMGenerationError:
            yield self._fallback_answer(context)

    def _prepare_turn(self, question, history=None, mode=None):
        if hasattr(self.engine, "ensure_semantic_context"):
            try:
                self.engine.ensure_semantic_context()
            except Exception:
                pass

        context = self.engine.retrieve_context(question)
        self.last_retrieval = _retrieval_labels(context)
        retrieved_context = str(context.get("content") or "").strip()

        print("QUESTION:")
        print(question)
        print()
        print("RETRIEVED CONTEXT:")
        print(retrieved_context)
        print()

        prompt = self.build_prompt(question, context, history=history, mode=mode)
        print("FINAL PROMPT:")
        print(prompt)
        print()
        return prompt, context

    def build_prompt(self, question, context, history=None, mode=None):
        """Build a RAG prompt with a required two-part answer format."""

        document_context = str(context.get("content") or "").strip()
        selected = normalize_chat_length_mode(mode)
        if selected != "unconstrained" and len(document_context) > MAX_CONTEXT_CHARS:
            document_context = document_context[:MAX_CONTEXT_CHARS].rsplit(" ", 1)[0]
        if not document_context:
            document_context = "(no matching passages were retrieved from the uploaded PDF)"

        history_block = self._format_history(history)
        length_note = CHAT_LENGTH_MODES[selected]["caption"]
        if selected == "concise":
            length_instruction = "Keep the whole answer brief (about 225 words)."
        elif selected == "standard":
            length_instruction = "Keep the whole answer moderately detailed (about 450 words)."
        else:
            length_instruction = "Write as fully as needed. There is no length cap."

        override_note = ""
        if requests_external_knowledge(question):
            override_note = (
                "OVERRIDE: The student asked for general/external knowledge beyond the PDF. "
                "You MUST fill the General information section with that extra answer. "
                "Still keep PDF-only material in From the PDF."
            )

        return f"""You are a smart study chatbot for one uploaded PDF.

Understand the student's question. Explain clearly in complete sentences.
Do not paste raw retrieval metadata. Teach from the evidence.
Honor any formatting the student requested (lists, one example per line, headings).
{length_instruction} ({length_note})
{override_note}

You MUST use this exact markdown structure:

{PDF_SECTION_HEADING}

Write only what can be supported by DOCUMENT CONTEXT. If the PDF does not
cover the question, write exactly:
"{NOT_FOUND_MESSAGE}"
If the student asked for extra general knowledge, still summarize what the PDF
supports here, then put the extra material in the next section.

{_general_section_rules(question)}

DOCUMENT CONTEXT:
{document_context}
{history_block}
QUESTION:
{question}

ANSWER:""".strip()

    @staticmethod
    def _format_history(history):
        if not history:
            return ""
        recent = history[-MAX_HISTORY_MESSAGES:]
        lines = []
        for message in recent:
            role = str(message.get("role") or "user").strip().lower()
            content = str(message.get("content") or "").strip()
            if not content:
                continue
            label = "Student" if role == "user" else "Assistant"
            lines.append(f"{label}: {content}")
        if not lines:
            return ""
        return "\nRECENT TURNS:\n" + "\n".join(lines) + "\n"

    def _fallback_answer(self, context):
        content = str(context.get("content") or "").strip()
        if content:
            if len(content) > MAX_CONTEXT_CHARS:
                content = content[:MAX_CONTEXT_CHARS].rsplit(" ", 1)[0]
            return (
                f"{PDF_SECTION_HEADING}\n\n{content}\n\n"
                f"{GENERAL_SECTION_HEADING}\n\n"
                f"{GENERAL_DISCLAIMER}\n"
                "The language model could not generate a follow-up explanation."
            )
        return (
            f"{PDF_SECTION_HEADING}\n\n{NOT_FOUND_MESSAGE}\n\n"
            f"{GENERAL_SECTION_HEADING}\n\n"
            f"{GENERAL_DISCLAIMER}\n"
            "The language model could not generate a follow-up explanation."
        )

    def parse_response(self, response, context=None):
        """Return the generated answer, ensuring section labels are present."""

        if response is None:
            return self._fallback_answer(context or {})

        text = str(response).strip()
        if not text:
            return self._fallback_answer(context or {})

        if PDF_SECTION_HEADING not in text:
            pdf_body = str((context or {}).get("content") or "").strip()
            if not pdf_body:
                pdf_body = NOT_FOUND_MESSAGE
            text = (
                f"{PDF_SECTION_HEADING}\n\n{text}\n\n"
                f"{GENERAL_SECTION_HEADING}\n\n"
                "Not needed - the PDF covers this question."
            )
        return text
