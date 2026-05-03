# 📚 DocuMind AI Pro

**DocuMind AI Pro** is a high-performance Retrieval-Augmented Generation (RAG) application designed for intelligent document interaction. It enables users to upload multiple documents and engage in a precise, context-aware conversation powered by OpenAI and FAISS.

---

## 🏗️ Architecture

The system follows a modular RAG architecture to ensure scalability, precision, and low latency.

```mermaid
graph TD
    subgraph Ingestion
        A[User Uploads Docs] --> B[Document Processor]
        B --> C[Text Chunks]
        C --> D[Embedding Service]
        D --> E[FAISS Vector Store]
    end

    subgraph Retrieval & Generation
        F[User Query] --> G[Query Embedding]
        G --> H[FAISS Search]
        H --> I[Context Retrieval]
        I --> J[Context Trimming & Deduplication]
        J --> K[Prompt Construction]
        K --> L[OpenAI LLM]
        L --> M[Streaming Response]
    end

    E -.-> H
    M --> N[User Interface]
```

### Architectural Components:
- **Document Processor**: Extracts text from PDF, DOCX, and TXT files. It cleans whitespace and implements overlapping chunking to preserve semantic context.
- **Embedding Service**: Converts text chunks into 384-dimensional vectors using local models (Sentence-Transformers) or 1536-dimensional vectors via OpenAI.
- **FAISS Manager**: Handles the local vector database, providing ultra-fast similarity search and persistent storage of indices.
- **Context Manager**: A custom logic layer in `app.py` that deduplicates chunks and trims context to fit within token budgets while maintaining relevance.

---

## 🚀 How It Works

1. **Document Ingestion**: 
   - Files are uploaded through the Streamlit interface.
   - `DocumentProcessor` breaks the document into chunks (default: 500 characters with 50 character overlap).
   - `EmbeddingService` generates a numerical representation (embedding) for each chunk.
2. **Vector Storage**:
   - Chunks and their corresponding embeddings are stored in a **FAISS** (Facebook AI Similarity Search) index.
   - Metadata (filename and chunk ID) is preserved for source attribution.
3. **Intelligent Retrieval**:
   - When a user asks a question, the query is converted into an embedding.
   - The system performs a similarity search against the FAISS index to find the $K$ most relevant document excerpts.
4. **Context-Strict Generation**:
   - The retrieved excerpts are sent to **OpenAI's GPT model** with a strict system prompt: *"Answer ONLY using the provided context. If the answer is not there, say I don't know."*
5. **Response & Citations**:
   - The AI generates a response and automatically cites the specific document and chunk number used for the answer.

---

## 🛠️ Technology Stack

| Category | Technology |
| :--- | :--- |
| **UI Framework** | Streamlit |
| **LLM Provider** | OpenAI (GPT-3.5-Turbo / GPT-4) |
| **Vector Search** | FAISS (Facebook AI Similarity Search) |
| **Embeddings** | HuggingFace Sentence-Transformers (`all-MiniLM-L6-v2`) |
| **Document Parsing** | PyPDF2, python-docx |
| **Language** | Python 3.9+ |
| **Data Handling** | NumPy, Scipy |

---

## ⚙️ Setup & Installation

### 1. Create Virtual Environment
It is recommended to use a virtual environment to manage dependencies.

```powershell
# Create venv
python -m venv .venv

# Activate venv (Windows)
.venv\Scripts\activate

# Activate venv (Mac/Linux)
# source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
Create a `.env` file in the root directory and add your OpenAI API key:
```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_CHAT_MODEL=gpt-3.5-turbo
```

---

## 🏃 How to Run

Launch the application using Streamlit:
```bash
streamlit run app.py
```
The application will be available at `http://localhost:8501`.

---

## 📖 Example Usage

1. **Upload**: Drag and drop a corporate policy PDF and a project technical specification DOCX into the sidebar.
2. **Index**: Click **"Process & Index"**.
3. **Ask**: 
   - *User*: "What is the policy for remote work according to the uploaded files?"
   - *DocuMind*: "According to the 'HR_Policy.pdf' (chunk 12), employees are eligible for 2 days of remote work per week starting from Q3. [Source: HR_Policy.pdf · chunk 12]"

---

## 👤 Author

**Likhith Thallam**  
*AIML Intern*  

---
*Developed with precision for intelligent document analysis.*
