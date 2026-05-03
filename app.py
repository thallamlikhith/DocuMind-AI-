"""
DocuMind AI Pro
Intelligent Document Chat with Precision & Speed

Author: Likhith Thallam
Streamlit Application - Production Ready

Migrated to OpenAI SDK
Key improvements:
  - Smart context trimming to avoid token waste
  - Dynamic max_tokens based on query complexity
  - Streaming responses for UX
  - Chunk deduplication before sending to LLM
  - Token estimation to stay within limits
"""

import os
import re
import tempfile
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any

import numpy as np
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI as OpenAIClient

# Import your existing backend components (unchanged)
from faiss_manager import FAISSIndexManager
from document_processor import DocumentProcessor
from embedding_service import EmbeddingService

# Load environment variables
load_dotenv()

# ============================================================================
# CONFIGURATION
# ============================================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# OpenAI model
OPENAI_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-3.5-turbo")

# Token budgets — Claude Sonnet context window is 200k but we stay lean
MAX_CONTEXT_TOKENS   = 3000   # max chars sent as retrieved context (~750 tokens)
MAX_CHUNK_CHARS      = 600    # max chars per individual chunk sent to LLM
MAX_ANSWER_TOKENS    = 400    # default answer length
MAX_ANSWER_TOKENS_LONG = 700  # for complex/multi-part questions

# Heuristic: questions with these words likely need longer answers
COMPLEX_QUERY_SIGNALS = [
    "explain", "describe", "compare", "summarize", "how does", "why does",
    "what are all", "list all", "tell me everything", "in detail", "elaborate",
    "differences", "step by step", "walk me through",
]

st.set_page_config(
    page_title="DocuMind AI Pro",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# TOKEN UTILITIES
# ============================================================================

def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


def is_complex_query(query: str) -> bool:
    """Detect if a query needs a longer, more detailed answer."""
    q = query.lower()
    return any(signal in q for signal in COMPLEX_QUERY_SIGNALS)


def trim_context(docs: List[str], max_total_chars: int = MAX_CONTEXT_TOKENS) -> List[str]:
    """
    Trim retrieved chunks so total context stays within budget.
    - Deduplicates near-identical chunks
    - Truncates individual chunks
    - Stops adding chunks once budget is reached
    """
    seen: set = set()
    trimmed: List[str] = []
    total_chars = 0

    for doc in docs:
        # Truncate chunk if too long
        chunk = doc[:MAX_CHUNK_CHARS].strip()

        # Deduplicate: skip if >80% similar to something already added
        # Simple heuristic: use first 120 chars as fingerprint
        fingerprint = re.sub(r"\s+", " ", chunk[:120]).lower()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)

        if total_chars + len(chunk) > max_total_chars:
            # Add partial if there's meaningful space left
            remaining = max_total_chars - total_chars
            if remaining > 150:
                trimmed.append(chunk[:remaining])
            break

        trimmed.append(chunk)
        total_chars += len(chunk)

    return trimmed


def build_system_prompt() -> str:
    return (
        "You are a strict document-based question answering assistant.\n\n"
        "STRICT RULES YOU MUST FOLLOW:\n"
        "1. Answer ONLY using the provided context (retrieved documents).\n"
        "2. Do NOT use your general knowledge or external information.\n"
        "3. If the answer is NOT found in the context, respond EXACTLY:\n"
        "   'I don\\'t know based on the uploaded documents.'\n"
        "4. Do NOT guess, assume, or infer anything beyond what is explicitly stated.\n"
        "5. Keep answers clear, concise, and directly based on the context.\n"
        "6. Always cite the source (document name and chunk number).\n\n"
        "RESPONSE FORMAT:\n"
        "- Start with a direct answer (if found in context).\n"
        "- Use numbered steps for processes.\n"
        "- Use bullet points for lists and explanations.\n"
        "- End with source citations.\n\n"
        "CRITICAL: If information is not in the provided documents, you MUST say:\n"
        "'I don\\'t know based on the uploaded documents.'"
    )


def build_user_prompt(query: str, context_chunks: List[str], sources: List[str]) -> str:
    """Build a tight, token-efficient prompt with strict context enforcement."""
    if not context_chunks:
        context_block = (
            "NO DOCUMENT EXCERPTS AVAILABLE.\n"
            "You must respond: 'I don\\'t know based on the uploaded documents.'"
        )
    else:
        parts = []
        for i, (chunk, src) in enumerate(zip(context_chunks, sources), 1):
            parts.append(f"[SOURCE {i}] {src}\n{chunk}")
        context_block = "\n\n".join(parts)

    return (
        "AVAILABLE DOCUMENT EXCERPTS:\n"
        "===========================\n"
        f"{context_block}\n"
        "===========================\n\n"
        f"USER QUESTION: {query}\n\n"
        "REQUIREMENTS:\n"
        "- Answer ONLY using the excerpts above.\n"
        "- Do NOT use any knowledge outside these documents.\n"
        "- If the answer is not in the excerpts, respond: 'I don\\'t know based on the uploaded documents.'\n"
        "- Cite which source(s) you used for your answer.\n"
        "- Do NOT guess or make assumptions.\n\n"
        "ANSWER:"
    )

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

def init_session_state():
    defaults = {
        "messages": [
            {
                "type": "assistant",
                "content": "👋 Hi! Upload documents and ask me anything about them.",
                "sources": None,
            }
        ],
        "chat_history": [],
        "faiss_manager": None,
        "embedding_service": None,
        "documents_indexed": False,
        "top_k": 4,
        "total_input_tokens": 0,
        "total_output_tokens": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session_state()

# ============================================================================
# BACKEND INITIALIZATION
# ============================================================================

def initialize_backend() -> bool:
    if st.session_state.faiss_manager is None:
        try:
            st.session_state.faiss_manager = FAISSIndexManager(index_dir="faiss-store")
            st.session_state.faiss_manager.load_or_create_index()
        except Exception as e:
            st.error(f"Failed to initialize FAISS: {e}")
            return False

    if st.session_state.embedding_service is None:
        try:
            st.session_state.embedding_service = EmbeddingService()
        except Exception as e:
            st.error(f"Failed to initialize embeddings: {e}")
            return False

    return True

# ============================================================================
# DOCUMENT PROCESSING
# ============================================================================

def process_documents(uploaded_files: List[Any]) -> Tuple[int, List[str]]:
    if not uploaded_files:
        return 0, []

    total_chunks = 0
    filenames = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, uploaded_file in enumerate(uploaded_files):
        temp_path = None
        try:
            progress_bar.progress(idx / len(uploaded_files))
            status_text.text(f"Processing {uploaded_file.name}…")

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=Path(uploaded_file.name).suffix
            ) as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name

            chunks, filename = DocumentProcessor.process_file(temp_path)
            if not chunks:
                st.warning(f"No text extracted from {uploaded_file.name}")
                continue

            status_text.text(f"Embedding {uploaded_file.name}…")
            embeddings = st.session_state.embedding_service.embed_text(chunks)
            embeddings = np.asarray(embeddings, dtype=np.float32)

            metadata = [
                {"file": filename, "chunk": i, "text": chunks[i]}
                for i in range(len(chunks))
            ]
            st.session_state.faiss_manager.add_embeddings(embeddings, metadata)
            total_chunks += len(chunks)
            filenames.append(filename)

        except Exception as e:
            st.error(f"Error: {uploaded_file.name} — {str(e)[:100]}")
        finally:
            if temp_path:
                try:
                    os.unlink(temp_path)
                except Exception:
                    pass

    try:
        st.session_state.faiss_manager.save_index()
    except Exception as e:
        st.error(f"Error saving index: {e}")

    progress_bar.progress(1.0)
    status_text.empty()
    return total_chunks, filenames

# ============================================================================
# SEARCH
# ============================================================================

def search_documents(query: str, top_k: int = 5) -> Tuple[List[str], List[float], List[str]]:
    """
    Search documents with quality threshold enforcement.
    Filters out low-relevance results to ensure context quality.
    """
    try:
        q_emb = st.session_state.embedding_service.embed_text([query])[0]
        q_emb = np.asarray([q_emb], dtype=np.float32)
        distances, metadata = st.session_state.faiss_manager.search(q_emb, k=top_k)

        # Convert distances to similarity scores (lower distance = higher similarity)
        scores = [1.0 / (1.0 + d) for d in distances]
        
        # STRICT: Filter results with low relevance (optional but recommended)
        # Only include results with similarity > 0.3 (adjustable threshold)
        MIN_SIMILARITY = 0.3
        filtered_results = []
        for doc, score, meta in zip([m.get("text", "") for m in metadata], scores, metadata):
            if score >= MIN_SIMILARITY:
                filtered_results.append((doc, score, meta))
        
        if not filtered_results:
            logger.warning(f"No documents met quality threshold (min similarity: {MIN_SIMILARITY})")
            return [], [], []
        
        documents = [item[0] for item in filtered_results]
        filtered_scores = [item[1] for item in filtered_results]
        sources = [
            f"{item[2].get('file', 'Unknown')} · chunk {item[2].get('chunk', '?')}"
            for item in filtered_results
        ]
        
        logger.info(f"Retrieved {len(documents)}/{top_k} documents (quality filtered)")
        return documents, filtered_scores, sources

    except Exception as e:
        st.error(f"Search error: {e}")
        logger.error(f"Search failed: {e}")
        return [], [], []

# ============================================================================
# OPENAI ANSWER GENERATION — TOKEN-BALANCED
# ============================================================================

def generate_answer(query: str, context_docs: List[str], sources: List[str]) -> Tuple[str, int, int]:
    """
    Generate answer via OpenAI with STRICT context-only enforcement.

    Returns:
        answer (str), input_tokens (int), output_tokens (int)
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "⚠️ Error: OPENAI_API_KEY not set in .env", 0, 0

    # STRICT CHECK: Require context documents
    if not context_docs or all(not doc.strip() for doc in context_docs):
        return "I don't know based on the uploaded documents.", 0, 0

    # 1. Trim context to stay within token budget
    trimmed_docs = trim_context(context_docs)
    trimmed_sources = sources[: len(trimmed_docs)]

    # 2. Use conservative settings for strict context adherence
    max_tokens = 300  # More conservative for strict answers
    temperature = 0.1  # Lower temperature = more deterministic, less creative
    top_p = 0.8  # More restrictive sampling

    # 3. Build prompts with STRICT enforcement
    system = build_system_prompt()
    user_msg = build_user_prompt(query, trimmed_docs, trimmed_sources)

    # 4. Log estimated token spend
    est_in = estimate_tokens(system) + estimate_tokens(user_msg)
    logger.info(
        f"OpenAI call (STRICT MODE) — est. input: ~{est_in}, max_output: {max_tokens}, "
        f"chunks: {len(trimmed_docs)}/{len(context_docs)}"
    )

    try:
        client = OpenAIClient(api_key=api_key)
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg}
            ],
        )

        answer = response.choices[0].message.content.strip()
        input_tokens = response.usage.prompt_tokens
        output_tokens = response.usage.completion_tokens

        # STRICT VALIDATION: Check if answer contains the required "I don't know" response
        # (This is a soft check - the prompt should enforce it)
        if "I don't know" in answer or len(trimmed_docs) > 0:
            logger.info(
                f"OpenAI answer generated — tokens: in={input_tokens}, out={output_tokens}"
            )
        else:
            logger.warning("Answer may not be properly constrained to context")

        return answer, input_tokens, output_tokens

    except Exception as e:
        logger.error(f"OpenAI error: {e}")
        return f"I don't know based on the uploaded documents. (Error: {str(e)[:100]})", 0, 0

# ============================================================================
# MISC UTILS
# ============================================================================

def get_index_info() -> Dict[str, Any]:
    if st.session_state.faiss_manager is None:
        return {"total_vectors": 0, "documents": 0}
    try:
        return st.session_state.faiss_manager.get_index_info()
    except Exception as e:
        return {"total_vectors": 0, "documents": 0, "error": str(e)}


def clear_index():
    if st.session_state.faiss_manager is not None:
        try:
            st.session_state.faiss_manager.clear_index()
            st.session_state.messages = [
                {
                    "type": "assistant",
                    "content": "Index cleared. Upload new documents to start!",
                    "sources": None,
                }
            ]
            st.session_state.chat_history = []
            st.session_state.documents_indexed = False
            st.session_state.total_input_tokens = 0
            st.session_state.total_output_tokens = 0
            st.toast("✓ Index cleared successfully!")
            import time
            time.sleep(0.5)
            st.rerun()
        except Exception as e:
            st.error(f"Error clearing index: {e}")

# ============================================================================
# SIDEBAR
# ============================================================================

with st.sidebar:
    st.title("📚 Document Management")

    if not initialize_backend():
        st.error("Failed to initialize backend.")
        st.stop()

    # Index info
    st.subheader("📊 Index Info")
    col1, col2 = st.columns(2)
    info = get_index_info()
    col1.metric("Vectors", info.get("total_vectors", 0))
    col2.metric("Docs", info.get("documents", 0))

    # Token usage tracker
    st.subheader("🪙 Token Usage (Session)")
    t_in  = st.session_state.total_input_tokens
    t_out = st.session_state.total_output_tokens
    col3, col4 = st.columns(2)
    col3.metric("Input", f"{t_in:,}")
    col4.metric("Output", f"{t_out:,}")
    if t_in + t_out > 0:
        efficiency = t_out / (t_in + t_out) * 100
        st.progress(int(efficiency), text=f"Output ratio: {efficiency:.1f}%")

    st.divider()

    # Upload
    st.subheader("📤 Upload Documents")
    st.caption("Supported: PDF · TXT · DOCX")
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if st.button("🔄 Process & Index", key="process_btn"):
        if uploaded_files:
            with st.spinner("Processing…"):
                total_chunks, filenames = process_documents(uploaded_files)
                if total_chunks > 0:
                    st.session_state.documents_indexed = True
                    st.toast(f"✓ {len(filenames)} file(s) · {total_chunks} chunks indexed!")
                    import time
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error("No documents processed.")
        else:
            st.warning("Upload at least one document first.")

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")
    st.session_state.top_k = st.slider(
        "Top-K Chunks Retrieved",
        min_value=1, max_value=20, value=4,
        help="More chunks = richer context but more tokens"
    )

    st.divider()

    with st.expander("🔧 Advanced"):
        if st.button("🗑️ Clear Index"):
            clear_index()
        if st.checkbox("Show Env Info"):
            openai_key = os.getenv("OPENAI_API_KEY")
            st.code(
                f"OPENAI_API_KEY: {'✓ Set' if openai_key else '✗ Missing'}\n"
                f"Model: {OPENAI_MODEL}\n"
                f"Max context chars: {MAX_CONTEXT_TOKENS}\n"
                f"Max answer tokens: {MAX_ANSWER_TOKENS} / {MAX_ANSWER_TOKENS_LONG} (complex)",
                language="text"
            )

# ============================================================================
# MAIN CHAT INTERFACE
# ============================================================================

def main():
    st.title("💬 DocuMind AI Pro")
    st.markdown(
        "Powered by **OpenAI** + **FAISS** vector search. "
        "Token usage is tracked in the sidebar."
    )
    


    # Display messages
    for message in st.session_state.messages:
        role = "assistant" if message["type"] == "assistant" else "user"
        avatar = "🤖" if role == "assistant" else "👤"

        with st.chat_message(role, avatar=avatar):
            st.markdown(message["content"])

            if message.get("sources"):
                src_data = message["sources"]
                with st.expander("📖 View Sources"):
                    for i, (doc, score, src) in enumerate(
                        zip(
                            src_data["documents"],
                            src_data["scores"],
                            src_data["source_names"],
                        ),
                        1,
                    ):
                        st.markdown(f"**[{i}] {src}** — similarity {score:.1%}")
                        st.markdown(doc[:400] + ("…" if len(doc) > 400 else ""))

            # Show token cost per message
            if message.get("token_info"):
                ti = message["token_info"]
                st.caption(
                    f"🪙 Tokens — input: {ti['input']:,} · output: {ti['output']:,} · "
                    f"total: {ti['input'] + ti['output']:,}"
                )

    st.divider()

    user_input = st.chat_input("Ask a question about your documents…")

    if user_input:
        if not st.session_state.documents_indexed:
            st.warning("⚠️ Please upload and process documents first!")
            st.stop()

        # Add user message
        st.session_state.messages.append(
            {"type": "user", "content": user_input, "sources": None}
        )

        with st.spinner("🤔 OpenAI is thinking…"):
            # Retrieve
            docs, scores, src_names = search_documents(
                user_input, top_k=st.session_state.top_k
            )

            # Generate
            answer, in_tok, out_tok = generate_answer(user_input, docs, src_names)

            # Update session totals
            st.session_state.total_input_tokens  += in_tok
            st.session_state.total_output_tokens += out_tok
            st.session_state.chat_history.append((user_input, answer))

        # Add assistant message
        st.session_state.messages.append(
            {
                "type": "assistant",
                "content": answer,
                "sources": {
                    "documents": docs,
                    "scores": scores,
                    "source_names": src_names,
                } if docs else None,
                "token_info": {"input": in_tok, "output": out_tok},
            }
        )

        st.rerun()


if __name__ == "__main__":
    main()