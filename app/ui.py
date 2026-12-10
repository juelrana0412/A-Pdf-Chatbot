
import streamlit as st
import requests
import json
import re

from pathlib import Path
from datetime import datetime


# ---------------- CONFIGURATION ----------------

API_URL = "http://127.0.0.1:8000/ask"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FIGURES_FILE = PROJECT_ROOT / "extracted" / "figures.json"
TABLES_FILE = PROJECT_ROOT / "extracted" / "tables.json"


# ---------------- PAGE CONFIGURATION ----------------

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


# ---------------- MATH FORMATTING ----------------

def format_math(text):

    if not text:
        return text

    # Convert LaTeX display delimiters to Streamlit-compatible delimiters
    text = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: "$$\n" + m.group(1).strip() + "\n$$",
        text,
        flags=re.DOTALL
    )

    # Convert LaTeX inline delimiters
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: "$" + m.group(1).strip() + "$",
        text,
        flags=re.DOTALL
    )

    # Convert malformed square-bracketed equations
    def normalize_equation(match):

        equation = match.group(1).strip()

        # Only process bracketed content that looks like a LaTeX equation
        if "\\" not in equation:
            return match.group(0)

        if not re.search(r"[=+\-*/^_]", equation):
            return match.group(0)

        equation = equation.replace(";", " ")
        equation = equation.replace(r"\_", "_")

        # Fix coefficient-variable formatting, e.g. beta_i,x_i
        equation = re.sub(
            r",\s*(?=[a-zA-Z\\])",
            " ",
            equation
        )

        equation = re.sub(r"\s+", " ", equation).strip()

        return f"\n$$\n{equation}\n$$\n"

    text = re.sub(
        r"\[\s*(.*?)\s*\]",
        normalize_equation,
        text,
        flags=re.DOTALL
    )

    # Convert simple parenthesized LaTeX symbols into inline math
    text = re.sub(
        r"(?<![A-Za-z])\(\s*(\\[A-Za-z]+(?:_[A-Za-z0-9{}]+)?(?:\^[A-Za-z0-9{}]+)?)\s*\)",
        r"$\1$",
        text
    )

    return text


# ---------------- LOAD METADATA ----------------

@st.cache_data
def load_json(path):

    if not path.exists():
        return []

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


figures = load_json(FIGURES_FILE)
tables = load_json(TABLES_FILE)


# ---------------- SESSION STATE ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# ---------------- EVIDENCE DISPLAY ----------------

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
                st.caption(f"Retrieval score: {score:.4f}")

            # Figure evidence
            if source_id.lower().startswith("figure"):

                matches = [
                    figure for figure in figures
                    if figure.get("label", "").lower()
                    == source_id.lower()
                    and figure.get("page") == page
                ]

                if matches:

                    figure = matches[0]

                    image_path = PROJECT_ROOT / figure["image_path"]

                    st.markdown(f"**{figure['label']}**")
                    st.write(figure.get("caption", ""))

                    if image_path.exists():
                        st.image(
                            str(image_path),
                            caption=f"{source_id} — Page {page}",
                            use_container_width=True
                        )
                    else:
                        st.warning("Figure image not found.")

                else:
                    st.info("Figure metadata not found.")

            # Table evidence
            elif source_id.lower().startswith("table"):

                matches = [
                    table for table in tables
                    if table.get("label", "").lower()
                    == source_id.lower()
                    and table.get("page") == page
                ]

                if matches:

                    table = matches[0]

                    st.markdown(f"**{table['label']}**")
                    st.write(table.get("caption", ""))

                    rows = table.get("rows", [])

                    if rows:
                        st.dataframe(
                            rows,
                            use_container_width=True,
                            hide_index=True
                        )

                else:
                    st.info("Table metadata not found.")

            else:
                st.caption("Text document source.")


# ---------------- REPORT GENERATION ----------------

def generate_report():

    report = "# NidusLab Multimodal PDF Chatbot Report\n\n"

    report += (
        f"Generated: "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )

    for index, message in enumerate(
        st.session_state.messages, 1
    ):

        report += f"## Conversation {index}\n\n"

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


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.header("📚 About")

    st.write(
        "A multimodal RAG chatbot that answers questions "
        "using Machine Learning Essentials PDF."
    )

    st.divider()

    st.subheader("Technology")

    st.write("- Text RAG: FAISS + Groq")
    st.write("- Figure RAG: Qwen2.5-VL")
    st.write("- Table RAG: Groq")
    st.write("- Calculator: Python AST")
    st.write("- Backend: FastAPI")

    st.divider()

    st.subheader("Document Information")

    st.write(f"Figures extracted: {len(figures)}")
    st.write(f"Tables extracted: {len(tables)}")

    st.divider()

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:

        st.download_button(
            label="📥 Download Report",
            data=generate_report(),
            file_name="niduslab_chatbot_report.md",
            mime="text/markdown",
            use_container_width=True
        )


# ---------------- DISPLAY CHAT HISTORY ----------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(format_math(message["content"]))

        if message.get("sources"):
            display_evidence(message["sources"])

        calculation = message.get("calculation")

        if calculation:

            st.success(
                f"Calculation: "
                f"{calculation.get('expression')} = "
                f"{calculation.get('result')}"
            )


# ---------------- CHAT INPUT ----------------

question = st.chat_input(
    "Ask about the PDF, a figure, a table, or a calculation..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Analyzing document and generating answer..."
        ):

            try:

                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=180
                )

                response.raise_for_status()

                data = response.json()

                answer = format_math(data["answer"])

                sources = data.get("sources", [])

                calculation = data.get("calculation")

                st.markdown(answer)

                if calculation:

                    st.success(
                        f"Calculation: "
                        f"{calculation.get('expression')} = "
                        f"{calculation.get('result')}"
                    )

                if sources:
                    display_evidence(sources)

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
