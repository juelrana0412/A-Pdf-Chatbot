
import streamlit as st
import requests
from datetime import datetime

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(
    page_title="NidusLab PDF Chatbot",
    page_icon="📚",
    layout="centered"
)

st.title("📚 NidusLab PDF Chatbot")
st.caption("Ask questions about Machine Learning Essentials PDF.")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:
    st.header("About")
    st.write(
        "A PDF-based RAG chatbot that answers "
        "questions using the Machine Learning Essentials document."
    )

    st.divider()

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    # Generate conversation report
    if st.session_state.messages:
        report = "# NidusLab PDF Chatbot Report\n\n"
        report += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

        for index, message in enumerate(st.session_state.messages, 1):
            report += f"## Conversation {index}\n\n"
            report += f"**{message['role'].capitalize()}:**\n\n"
            report += f"{message['content']}\n\n"

            if message.get("sources"):
                report += "**Sources:**\n\n"
                for source in message["sources"]:
                    report += (
                        f"- Page {source['page']} "
                        f"(Score: {source['score']:.4f})\n"
                    )

            if message.get("calculation"):
                calc = message["calculation"]
                report += (
                    f"\n**Calculation:** {calc.get('expression')} "
                    f"= {calc.get('result')}\n"
                )

            report += "\n---\n\n"

        st.download_button(
            label="📥 Download Report",
            data=report,
            file_name="chatbot_report.md",
            mime="text/markdown",
            use_container_width=True
        )

# Display conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("📄 View Sources"):
                for source in message["sources"]:
                    st.write(
                        f"Page {source['page']} | "
                        f"Score: {source['score']:.4f}"
                    )

        if message.get("calculation"):
            calc = message["calculation"]
            st.success(
                f"Calculation: {calc.get('expression')} "
                f"= {calc.get('result')}"
            )

# Chat input
question = st.chat_input("Ask something about the PDF...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"question": question},
                    timeout=120
                )

                response.raise_for_status()
                data = response.json()

                answer = data["answer"]
                sources = data.get("sources", [])
                calculation = data.get("calculation")

                st.markdown(answer)

                if calculation:
                    st.success(
                        f"Calculation: {calculation.get('expression')} "
                        f"= {calculation.get('result')}"
                    )

                if sources:
                    with st.expander("📄 View Sources"):
                        for source in sources:
                            st.write(
                                f"Page {source['page']} | "
                                f"Score: {source['score']:.4f}"
                            )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "calculation": calculation
                })

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to the API. "
                    "Please start the FastAPI server first."
                )

            except requests.exceptions.RequestException as error:
                st.error(f"API request failed: {error}")

            except Exception as error:
                st.error(f"Something went wrong: {error}")
