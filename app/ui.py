
import streamlit as st
import requests
import json
import re
import time

from pathlib import Path
from datetime import datetime


# ==================================================
# CONFIGURATION
# ==================================================

import os

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)

API_URL = f"{API_BASE_URL}/ask"
STREAM_API_URL = f"{API_BASE_URL}/ask/stream"
CONVERSATIONS_URL = f"{API_BASE_URL}/conversations"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FIGURES_FILE = PROJECT_ROOT / "extracted" / "figures.json"
TABLES_FILE = PROJECT_ROOT / "extracted" / "tables.json"


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NidusLab Multimodal PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 NidusLab Multimodal PDF Chatbot")

st.caption(
    "Ask questions about text, figures, tables, and calculations "
    "from Machine Learning Essentials."
)


# ==================================================
# SESSION STATE
# ==================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = None


# ==================================================
# MATHEMATICAL AND MARKDOWN RENDERING
# ==================================================

def is_standalone_equation(line):

    stripped = line.strip()

    if not stripped:
        return False

    # Do not interpret Markdown or code as equations.
    if stripped.startswith(
        ("#", "-", "*", ">", "|", "$", "```")
    ):
        return False

    if "=" not in stripped:
        return False

    has_latex = bool(
        re.search(
            r"\\[a-zA-Z]+|_[{a-zA-Z0-9]|\\\^",
            stripped
        )
    )

    if not has_latex:
        return False

    # Equation must start with a mathematical expression,
    # not explanatory text such as "where", "because", etc.
    starts_like_equation = bool(
        re.match(
            r"^(?:\\[a-zA-Z]+|[a-zA-Z](?:_[{a-zA-Z0-9}]+)?(?:\s*)=)",
            stripped
        )
    )

    if not starts_like_equation:
        return False

    # Avoid converting explanatory sentences into equations.
    prose_words = re.findall(
        r"\b(?:where|because|which|that|when|while|since|"
        r"indicates|means|represents|is|are|the|and|with)\b",
        stripped,
        flags=re.IGNORECASE
    )

    if len(prose_words) >= 2:
        return False

    return True


def normalize_inline_math(text):

    # Convert escaped dollar math:
    # \$\beta_0$ -> \(\beta_0\)

    text = re.sub(
        r"\\\$(.+?)\$",
        lambda m: r"\(" + m.group(1).strip() + r"\)",
        text
    )

    # Convert \( ... \) to Streamlit inline math $ ... $

    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: "$" + m.group(1).strip() + "$",
        text,
        flags=re.DOTALL
    )

    return text


def render_response(text):

    if not text:
        return

    text = normalize_inline_math(text)

    lines = text.splitlines()

    markdown_buffer = []

    def flush_markdown():

        if markdown_buffer:

            content = "\n".join(markdown_buffer).strip()

            if content:
                st.markdown(content)

            markdown_buffer.clear()

    i = 0

    inside_code_block = False

    while i < len(lines):

        line = lines[i]
        stripped = line.strip()

        # ------------------------------------------
        # Preserve fenced code blocks
        # ------------------------------------------

        if stripped.startswith("```"):

            inside_code_block = not inside_code_block

            markdown_buffer.append(line)

            i += 1
            continue

        if inside_code_block:

            markdown_buffer.append(line)

            i += 1
            continue

        # ------------------------------------------
        # Handle explicit display math
        # \[ ... \]
        # ------------------------------------------

        if stripped.startswith(r"\["):

            flush_markdown()

            equation_lines = []

            first_part = stripped[2:]

            if r"\]" in first_part:

                equation = first_part.split(r"\]", 1)[0]

                st.latex(equation.strip())

            else:

                equation_lines.append(first_part)

                i += 1

                while i < len(lines):

                    current = lines[i]

                    if r"\]" in current:

                        equation_lines.append(
                            current.split(r"\]", 1)[0]
                        )

                        break

                    equation_lines.append(current)

                    i += 1

                st.latex(
                    "\n".join(equation_lines).strip()
                )

            i += 1
            continue

        # ------------------------------------------
        # Handle standalone raw equations
        # ------------------------------------------

        if is_standalone_equation(stripped):

            flush_markdown()

            st.latex(stripped)

            i += 1
            continue

        # ------------------------------------------
        # Normal Markdown / explanation
        # ------------------------------------------

        markdown_buffer.append(line)

        i += 1

    flush_markdown()


# ==================================================
# LOAD METADATA
# ==================================================

@st.cache_data
def load_json(path):

    if not path.exists():
        return []

    try:

        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):

        return []


figures = load_json(FIGURES_FILE)
tables = load_json(TABLES_FILE)


# ==================================================
# API HELPERS
# ==================================================

def stream_answer(question, conversation_id, answer_placeholder):

    full_answer = ""
    sources = []
    calculation = None

    last_update = time.monotonic()
    update_interval = 0.08

    response = requests.post(
        STREAM_API_URL,
        json={
            "question": question,
            "conversation_id": conversation_id
        },
        stream=True,
        timeout=(15, 300)
    )

    response.raise_for_status()

    try:
        for line in response.iter_lines(decode_unicode=True):

            if not line:
                continue

            if isinstance(line, bytes):
                line = line.decode("utf-8")

            if not line.startswith("data: "):
                continue

            event = json.loads(line[6:])

            event_type = event.get("type")
            content = event.get("content")

            if event_type == "conversation":
                conversation_id = content

            elif event_type == "token":

                full_answer += content or ""

                # Update UI periodically instead of every token
                now = time.monotonic()

                if now - last_update >= update_interval:

                    answer_placeholder.markdown(
                        full_answer + "▌"
                    )

                    last_update = now

            elif event_type == "sources":
                sources = content or []

            elif event_type == "calculation":
                calculation = content

            elif event_type == "error":
                raise RuntimeError(content)

            elif event_type == "stream_end":
                conversation_id = event.get(
                    "conversation_id",
                    conversation_id
                )

        # Render remaining text after streaming finishes
        answer_placeholder.markdown(full_answer)

    finally:
        response.close()

    return {
        "answer": full_answer,
        "sources": sources,
        "calculation": calculation,
        "conversation_id": conversation_id
    }


def fetch_conversations():

    response = requests.get(
        CONVERSATIONS_URL,
        timeout=15
    )

    response.raise_for_status()

    return response.json().get("conversations", [])


def create_conversation():

    response = requests.post(
        CONVERSATIONS_URL,
        timeout=15
    )

    response.raise_for_status()

    return response.json()["conversation_id"]


def fetch_conversation(conversation_id):

    response = requests.get(
        f"{CONVERSATIONS_URL}/{conversation_id}",
        timeout=15
    )

    response.raise_for_status()

    return response.json()


def remove_conversation(conversation_id):

    response = requests.delete(
        f"{CONVERSATIONS_URL}/{conversation_id}",
        timeout=15
    )

    response.raise_for_status()

    return response.json()


def load_chat(conversation_id):

    data = fetch_conversation(conversation_id)

    st.session_state.current_conversation_id = conversation_id

    st.session_state.messages = [
        {
            "role": message["role"],
            "content": message["content"],
            "sources": message.get("sources") or [],
            "calculation": message.get("calculation")
        }
        for message in data.get("messages", [])
    ]


# ==================================================
# EVIDENCE DISPLAY
# ==================================================

def display_evidence(sources):

    if not sources:
        return

    for source in sources:

        source_id = source.get("chunk_id", "")
        page = source.get("page", "Unknown")
        score = source.get("score")

        with st.expander(
            f"📄 Source: {source_id} | Page {page}",
            expanded=False
        ):

            if score is not None:
                st.caption(
                    f"Retrieval score: {score:.4f}"
                )

            # --------------------------------------
            # Figure evidence
            # --------------------------------------

            if source_id.lower().startswith("figure"):

                matches = [
                    figure for figure in figures
                    if figure.get("label", "").lower()
                    == source_id.lower()
                    and figure.get("page") == page
                ]

                if matches:

                    figure = matches[0]

                    image_path = (
                        PROJECT_ROOT / figure["image_path"]
                    )

                    st.markdown(
                        f"**{figure['label']}**"
                    )

                    st.write(
                        figure.get("caption", "")
                    )

                    if image_path.exists():

                        st.image(
                            str(image_path),
                            caption=f"{source_id} — Page {page}",
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "Figure image not found."
                        )

                else:

                    st.info(
                        "Figure metadata not found."
                    )

            # --------------------------------------
            # Table evidence
            # --------------------------------------

            elif source_id.lower().startswith("table"):

                matches = [
                    table for table in tables
                    if table.get("label", "").lower()
                    == source_id.lower()
                    and table.get("page") == page
                ]

                if matches:

                    table = matches[0]

                    st.markdown(
                        f"**{table['label']}**"
                    )

                    st.write(
                        table.get("caption", "")
                    )

                    rows = table.get("rows", [])

                    if rows:

                        st.dataframe(
                            rows,
                            use_container_width=True,
                            hide_index=True
                        )

                else:

                    st.info(
                        "Table metadata not found."
                    )

            else:

                st.caption(
                    "Text document source."
                )


# ==================================================
# REPORT GENERATION
# ==================================================

def generate_report():

    report = (
        "# NidusLab Multimodal PDF Chatbot Report\n\n"
    )

    report += (
        f"Generated: "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )

    for index, message in enumerate(
        st.session_state.messages, 1
    ):

        report += f"## Message {index}\n\n"

        report += (
            f"**{message['role'].capitalize()}:**\n\n"
        )

        report += f"{message['content']}\n\n"

        sources = message.get("sources", [])

        if sources:

            report += "**Sources:**\n\n"

            for source in sources:

                report += (
                    f"- {source.get('chunk_id', 'Document')}"
                    f" — Page {source.get('page', 'Unknown')}"
                )

                score = source.get("score")

                if score is not None:
                    report += f" (Score: {score:.4f})"

                report += "\n"

        calculation = message.get("calculation")

        if calculation:

            report += (
                f"\n**Calculation:** "
                f"{calculation.get('expression')} = "
                f"{calculation.get('result')}\n"
            )

        report += "\n---\n\n"

    return report


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.header("📚 Chat History")

    # ----------------------------------------------
    # New conversation
    # ----------------------------------------------

    if st.button(
        "➕ New Chat",
        use_container_width=True,
        type="primary"
    ):

        try:

            conversation_id = create_conversation()

            st.session_state.current_conversation_id = (
                conversation_id
            )

            st.session_state.messages = []

            st.rerun()

        except requests.exceptions.RequestException as error:

            st.error(
                f"Could not create chat: {error}"
            )

    st.divider()

    st.subheader("Previous Conversations")

    # ----------------------------------------------
    # Previous conversations
    # ----------------------------------------------

    try:

        conversations = fetch_conversations()

        if conversations:

            for conversation in conversations:

                conversation_id = conversation["id"]
                title = conversation["title"]

                is_active = (
                    st.session_state.current_conversation_id
                    == conversation_id
                )

                if st.button(
                    f"{'🟢 ' if is_active else '💬 '}{title}",
                    key=f"conversation_{conversation_id}",
                    use_container_width=True,
                    type=(
                        "primary"
                        if is_active
                        else "secondary"
                    )
                ):

                    try:

                        load_chat(conversation_id)

                        st.rerun()

                    except requests.exceptions.RequestException as error:

                        st.error(
                            f"Could not load chat: {error}"
                        )

        else:

            st.info(
                "No previous conversations yet."
            )

    except requests.exceptions.RequestException:

        st.error(
            "Cannot load chat history. "
            "Please start the FastAPI server."
        )

    st.divider()

    # ----------------------------------------------
    # Delete current conversation
    # ----------------------------------------------

    current_id = (
        st.session_state.current_conversation_id
    )

    if current_id is not None:

        if st.button(
            "🗑️ Delete Current Chat",
            use_container_width=True
        ):

            try:

                remove_conversation(current_id)

                st.session_state.current_conversation_id = None
                st.session_state.messages = []

                st.rerun()

            except requests.exceptions.RequestException as error:

                st.error(
                    f"Could not delete chat: {error}"
                )

    # ----------------------------------------------
    # Download report
    # ----------------------------------------------

    if st.session_state.messages:

        st.download_button(
            label="📥 Download Report",
            data=generate_report(),
            file_name="niduslab_chatbot_report.md",
            mime="text/markdown",
            use_container_width=True
        )

    st.divider()

    # ----------------------------------------------
    # Technology
    # ----------------------------------------------

    st.subheader("Technology")

    st.write("- Text RAG: FAISS + Groq")
    st.write("- Figure RAG: Qwen2.5-VL")
    st.write("- Table RAG: Groq")
    st.write("- Calculator: Python AST")
    st.write("- Backend: FastAPI")
    st.write("- Chat History: SQLite")

    st.divider()

    # ----------------------------------------------
    # Document information
    # ----------------------------------------------

    st.subheader("Document Information")

    st.write(
        f"Figures extracted: {len(figures)}"
    )

    st.write(
        f"Tables extracted: {len(tables)}"
    )


# ==================================================
# AUTO LOAD LATEST CHAT
# ==================================================

if st.session_state.current_conversation_id is None:

    try:

        conversations = fetch_conversations()

        if conversations:

            latest_conversation = conversations[0]

            load_chat(
                latest_conversation["id"]
            )

    except requests.exceptions.RequestException:

        pass


# ==================================================
# DISPLAY CHAT HISTORY
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        # Render equations and normal Markdown separately
        render_response(message["content"])

        if message.get("sources"):

            display_evidence(
                message["sources"]
            )

        calculation = message.get("calculation")

        if calculation:

            st.success(
                f"Calculation: "
                f"{calculation.get('expression')} = "
                f"{calculation.get('result')}"
            )


# ==================================================
# CHAT INPUT
# ==================================================

question = st.chat_input(
    "Ask about the PDF, a figure, a table, or a calculation..."
)


if question:

    try:

        # ------------------------------------------
        # Ensure conversation exists
        # ------------------------------------------

        conversation_id = (
            st.session_state.current_conversation_id
        )

        if conversation_id is None:

            conversation_id = create_conversation()

            st.session_state.current_conversation_id = (
                conversation_id
            )

        # ------------------------------------------
        # Save user message in Streamlit session
        # ------------------------------------------

        st.session_state.messages.append({
            "role": "user",
            "content": question,
            "sources": [],
            "calculation": None
        })

        with st.chat_message("user"):
            st.markdown(question)

        # ------------------------------------------
        # Stream assistant response
        # ------------------------------------------

        with st.chat_message("assistant"):

            answer_placeholder = st.empty()

            with st.spinner("Analyzing document..."):

                data = stream_answer(
                    question=question,
                    conversation_id=conversation_id,
                    answer_placeholder=answer_placeholder
                )

            answer = data["answer"]
            sources = data["sources"]
            calculation = data["calculation"]

            # Update conversation ID if returned by API
            st.session_state.current_conversation_id = (
                data["conversation_id"]
            )

            # Render complete answer with math support
            answer_placeholder.empty()
            render_response(answer)

            # Show calculation
            if calculation:

                st.success(
                    f"Calculation: "
                    f"{calculation.get('expression')} = "
                    f"{calculation.get('result')}"
                )

            # Show evidence
            if sources:
                display_evidence(sources)

        # ------------------------------------------
        # Save assistant message in Streamlit session
        # FastAPI saves it in SQLite
        # ------------------------------------------

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "calculation": calculation
        })

    except requests.exceptions.ConnectionError:

        st.error(
            "Cannot connect to FastAPI. "
            "Please start the backend server."
        )

    except requests.exceptions.Timeout:

        st.error(
            "Request timed out. "
            "The model may need more time to respond."
        )

    except requests.exceptions.HTTPError as error:

        st.error(f"API error: {error}")

    except Exception as error:

        st.error(f"Something went wrong: {error}")