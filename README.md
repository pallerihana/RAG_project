# Smart RAG Assistant

A production-ready Retrieval-Augmented Generation (RAG) application built with Python, Streamlit, LangChain, Google Gemini, and ChromaDB.

This application provides a document question-answering chatbot interface. It processes uploaded documents (PDF, DOCX, TXT), embeds and stores their content in a local vector database, and generates grounded, hallucination-free answers using Google Gemini 2.5 Flash.

---

## RAG System Architecture

The application implements a complete RAG pipeline:

```
                  ┌────────────────────────┐
                  │   Uploaded Documents   │
                  │   (PDF, DOCX, TXT)     │
                  └───────────┬────────────┘
                              │
                      [DocumentLoader]
                              ▼
                  ┌────────────────────────┐
                  │    Extracted Texts     │
                  └───────────┬────────────┘
                              │
                     [DocumentSplitter]
                              ▼
                  ┌────────────────────────┐
                  │    Document Chunks     │
                  └───────────┬────────────┘
                              │
                     [EmbeddingManager]
                     (models/gemini-embedding-001)
                              ▼
                  ┌────────────────────────┐
                  │    Vector Database     │
                  │   (Local ChromaDB)     │
                  └───────────┬────────────┘
                              │
                     [VectorStoreManager]  ◄──── User Question
                              ▼
                  ┌────────────────────────┐
                  │ Top 5 Relevant Chunks  │
                  └───────────┬────────────┘
                              │
                      [RAGChainManager]
                     (gemini-2.5-flash)
                              ▼
                  ┌────────────────────────┐
                  │    Grounded Answer     │
                  │   + Source Citations   │
                  └────────────────────────┘
```

---

## Technology Stack

* **Frontend**: Streamlit
* **Orchestration**: LangChain
* **LLM**: Google Gemini 2.5 Flash (`gemini-2.5-flash`)
* **Embeddings**: Google Generative AI Embeddings (`models/gemini-embedding-001`)
* **Vector Database**: ChromaDB (`langchain-chroma`)
* **File Parsers**: `pypdf`, `python-docx`
* **Development Environment**: Python Virtual Environment

---

## Folder Structure

```
project/
├── app.py                     # Main Streamlit Frontend Application
├── requirements.txt           # Project Dependencies
├── data/                      # Temporary directory for uploaded files
├── vector_db/                 # Persistent local ChromaDB storage
├── utils/                     # Modular Utility Package
│   ├── __init__.py            # Package Initialization
│   ├── document_loader.py     # Document text extraction (PDF, DOCX, TXT)
│   ├── text_splitter.py       # Recursive text splitting / chunking
│   ├── embeddings.py          # Google embedding model initialization
│   ├── vector_store.py        # ChromaDB setup, storage, and retrieval
│   ├── rag_chain.py           # Gemini chat response generation & prompt wrapping
│   └── helpers.py             # Logging and API Key validator
└── README.md                  # Comprehensive Documentation (This File)
```

---

## Getting Started

Follow these steps to set up and run the application on your local machine:

### Prerequisites

Ensure you have Python 3.9+ installed.

### 1. Clone or Move into the Project Directory

```bash
cd c:/Users/palle/jatayv4/PriceAI/mernstack/RAG1
```

### 2. Create and Activate a Virtual Environment

On Windows (PowerShell):
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

On macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

Streamlit will launch the application and open it in your default web browser (typically at `http://localhost:8501`).

---

## How to Use the Application

1. **Enter API Key**: Provide your Google Gemini API Key in the password field in the sidebar. (Alternatively, you can set it as an environment variable: `export GEMINI_API_KEY="your-key"` before launching).
2. **Upload Documents**: Drag and drop or browse to upload one or more `.pdf`, `.docx`, or `.txt` files in the sidebar.
3. **Index Knowledge Base**: Click the **Process Docs** button. The progress bar will update through text extraction, chunking, embedding generation, and vector storage. Once completed, a confirmation toast will pop up.
4. **Chat**: Enter questions related to your uploaded documents in the chat input.
5. **Analyze Citations**: Expand the **View Sources & Citations** section under any assistant response to view the exact text snippets retrieved from your documents.
6. **Reset**: Click **Clear DB** in the sidebar to delete all stored vector databases, temporary files, and clear session history.

---

## Error Handling

* **Invalid API Key**: Instantly caught and reported using a quick API list test without wasting query tokens.
* **Format Errors**: Unsupported file formats or corrupted documents are skipped gracefully with user-facing warnings.
* **Grounded Answer Checks**: The system is designed to respond with `"I could not find this information in the uploaded documents."` if the retrieved text does not contain the answer, effectively preventing hallucinations.
