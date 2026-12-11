# System Architecture

## 1. Overview

PDF Chatbot uses a multimodal Retrieval-Augmented Generation (RAG) architecture. It converts a PDF into searchable text chunks, structured tables, and figures. When a user asks a question, the system retrieves relevant information and generates a context-based answer.

## 2. PDF Ingestion Pipeline

```mermaid
flowchart TD
    A[Input PDF] --> B[PDF Extraction]
    B --> C[Extract Text and Page Information]
    B --> D[Extract Tables]
    B --> E[Extract Figures]

    C --> F[Text Chunking]
    F --> G[Generate Embeddings]
    G --> H[FAISS Vector Index]

    D --> I[Structured Table Metadata]
    E --> J[Figure Images and Metadata]
```

### Ingestion Steps

1. **PDF Input:** The system receives `Machine_Learning_Essentials.pdf`.
2. **Text Extraction:** PyMuPDF extracts text and page information.
3. **Chunking:** Extracted text is divided into smaller chunks.
4. **Embedding Generation:** Sentence Transformers converts chunks into vector embeddings.
5. **Vector Storage:** FAISS stores embeddings for semantic retrieval.
6. **Table Extraction:** PyMuPDF and PDF parsing techniques extract table structures.
7. **Figure Processing:** Figures are extracted and stored with their metadata.

## 3. Question-to-Answer Pipeline

```mermaid
flowchart TD
    A[User Question] --> B[Query Router]

    B -->|Text Question| C[Hybrid Retriever]
    B -->|Table Question| D[Table Retriever]
    B -->|Figure Question| E[Figure Retriever]
    B -->|Calculation| F[Calculator]

    C --> G[FAISS + BM25]
    G --> H[RRF Fusion]
    H --> I[Cross-Encoder Reranking]
    I --> J[Relevant Text Context]

    D --> K[Table Context]
    E --> L[Vision Model-Qwen2.5-VL]

    J --> M[LLM-gpt 4.o]
    K --> M
    L --> N[Figure Answer]
    F --> O[Calculation Result]

    M --> P[Generated Answer]
    N --> Q[Final Response]
    O --> Q
    P --> Q
```

### Question Answering Steps

1. **User Query:** The user submits a question through the Streamlit interface or API.
2. **Query Routing:** The query router identifies the appropriate processing pipeline.
3. **Retrieval:** The relevant text, table, or figure information is retrieved.
4. **Hybrid Search:** Text retrieval combines FAISS vector search and BM25 keyword search.
5. **Reranking:** Reciprocal Rank Fusion combines retrieval results, followed by Cross-Encoder reranking.
6. **Answer Generation:** The LLM generates an answer using the retrieved context.
7. **Specialized Processing:** Figure questions use a vision-language model, while calculation questions use the calculator.
8. **Response:** The final answer is returned to the user.

## 4. Main Technologies

| Component | Technology |
|---|---|
| PDF Processing | PyMuPDF, pdfplumber |
| Chunking | Custom text chunking |
| Embeddings | Sentence Transformers |
| Vector Search | FAISS |
| Keyword Search | BM25 |
| Reranking | Cross-Encoder |
| Text LLM | Groq API |
| Vision Model | Ollama Qwen2.5-VL |
| Backend | FastAPI |
| Frontend | Streamlit |
| Deployment | Docker |

## 5. Important Design Considerations

- Text, tables, and figures use specialized processing paths.
- Hybrid retrieval improves the chance of finding relevant text.
- The LLM uses retrieved context to generate document-grounded answers.
- Incomplete or incorrectly extracted table data can affect answer quality.
- Vision-based answers depend on the quality of extracted figures and model interpretation.
