# PDF Multimodal RAG Chatbot

A PDF-based Multimodal Retrieval-Augmented Generation (RAG) application that allows users to ask questions about a machine learning textbook. It supports text, tables, figures, and mathematical calculations through specialized retrieval and processing pipelines.

## Features

- **PDF Text Extraction:** Extracts text and page information using PyMuPDF.
- **Table Extraction:** Extracts structured tables using PyMuPDF and PDF parsing techniques.
- **Figure Processing:** Extracts figures and uses a vision model to understand visual content.
- **Hybrid Retrieval:** Combines FAISS vector search, BM25 keyword search, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking.
- **LLM-Based Question Answering:** Generates answers using retrieved document context.
- **Figure Question Answering:** Retrieves relevant figures and uses a vision-language model for interpretation.
- **Table Question Answering:** Retrieves extracted table information and provides contextual explanations.
- **Mathematical Calculator:** Evaluates supported mathematical expressions using a restricted AST-based evaluator.
- **API:** Provides a FastAPI endpoint for question answering.
- **User Interface:** Provides a Streamlit-based interface.
- **Chat History:** Stores conversation history using the database layer.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| API | FastAPI |
| UI | Streamlit |
| PDF Processing | PyMuPDF, Camelot, pdfplumber |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 |
| Reranking | Cross-Encoder |
| LLM | Groq API |
| Vision Model | Ollama (Qwen2.5-VL) |
| Database | PostgreSQL |
| Containerization | Docker, Docker Compose |

## Project Structure

```text
A-Pdf-Chatbot/
├── app/
│   ├── main.py
│   ├── ui.py
│   ├── config.py
│   ├── ingestion/
│   │   ├── pdf_extractor.py
│   │   ├── table_extractor.py
│   │   ├── figure_processor.py
│   │   └── chunker.py
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   ├── vector_store.py
│   │   ├── retriever.py
│   │   ├── figure_retriever.py
│   │   └── table_retriever.py
│   ├── services/
│   │   ├── llm_service.py
│   │   ├── calculator.py
│   │   ├── qa_service.py
│   │   ├── vision_service.py
│   │   ├── figure_qa_service.py
│   │   ├── table_qa_service.py
│   │   └── query_router.py
│   ├── database/
│   └── schemas/
├── data/
├── extracted/
├── vectorstore/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Setup and Installation

### 1. Clone the repository

```bash
git clone https://github.com/juelrana0412/A-Pdf-Chatbot.git
cd A-Pdf-Chatbot
```

### 2. Install dependencies

Using uv:

```bash
uv sync
```

Alternatively:

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root.

```env
GROQ_API_KEY=your_groq_api_key
```

Configure other required environment variables according to the application settings, including database and vision-model connectivity.

### 4. Download vision model
Download vision model and run locally for understanding Figure

```bash
ollama pull qwen2.5vl:3b
```


### 5. Prepare the PDF

Place the source PDF inside:

```text
data/Machine_Learning_Essentials.pdf
```

Run the ingestion pipeline to generate extracted text, tables, figures, embeddings, and the FAISS index. Use the project's configured ingestion commands.

### 6. Run the API

```bash
uv run uvicorn app.main:app --reload
```

API documentation:

```text
http://localhost:8000/docs
```

### 7. Run the Streamlit UI

```bash
uv run streamlit run app/ui.py
```

## Run with Docker

Build and start the application:

```bash
docker compose up -d --build
```

Check running containers:

```bash
docker compose ps
```

Stop the containers:

```bash
docker compose down
```

## Limitations

- Table extraction may produce incorrect cell alignment, merged cells, or incomplete rows.
- Some tables may contain only column descriptions rather than complete algorithm entries.
- Answers can be incomplete or incorrect when the retrieved context is incomplete or poorly structured.

## Future Improvements

- Improve table column and row reconstruction.
- Add automated evaluation for retrieval and answer quality.
- Add more robust handling of scanned PDFs and complex layouts.


## Author

Md. Juel Rana

**Project:** PDF Multimodal RAG Chatbot
