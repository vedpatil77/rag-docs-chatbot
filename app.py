import json
import os
import sqlite3
import sys

# Ensure ChromaDB >= 3.35.0 SQLite requirement is met on older Linux containers (e.g. Streamlit Cloud).
if sys.platform != "win32" and sqlite3.sqlite_version_info < (3, 35, 0):
    try:
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
    except ImportError:
        pass

import streamlit as st

SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from build_index import CHROMA_DIR, CHUNKS_PATH, COLLECTION_NAME, build_index  # noqa: E402
from chunk_all import build_chunks  # noqa: E402
from rag_qa import DEFAULT_MODEL, answer_question  # noqa: E402
from retrieve import VALID_INSTITUTES, get_collection  # noqa: E402

CORPUS_DOCS = [
    ("IIT Bombay", "UG_RULE_BOOK.pdf", 52),
    ("IIT Kanpur", "Office_order_Code_of_Conduct_405.pdf", 1),
    ("IIT Madras", "Academic Affairs Secretary.pdf", 28),
    ("IIT Madras", "SLC Rulebook (2).pdf", 12),
    ("IIT Ropar", "Handbook of Information AY 2025-26.pdf", 88),
]

SAMPLE_QUESTIONS = [
    ("IIT Kanpur: Cell phone in exam", "At IIT Kanpur, what happens if a student is found in possession of a cell phone during an exam?"),
    ("IIT Bombay: Missing first 3 lectures", "At IIT Bombay, what happens if a student misses one of the first three lectures of a course?"),
    ("IIT Ropar: MCM scholarship", "At IIT Ropar, what is the monthly value and parental income limit for the Institute Merit-cum-Means (MCM) scholarship?"),
    ("Trap test: IIT Bombay ragging", "What is the official punishment for ragging at IIT Bombay according to its UG Rule Book?"),
]


def sync_api_key_from_secrets() -> None:
    """Populate GEMINI_API_KEY from Streamlit secrets when deployed on Streamlit Cloud."""
    if os.getenv("GEMINI_API_KEY"):
        return
    try:
        if "GEMINI_API_KEY" in st.secrets:
            os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass


@st.cache_resource(show_spinner="Loading vector database...")
def load_vector_collection():
    """Load the persisted ChromaDB collection, rebuilding it if missing (e.g. fresh deploy)."""
    if not os.path.exists(os.path.join(CHROMA_DIR, "chroma.sqlite3")):
        if not os.path.exists(CHUNKS_PATH):
            chunks = build_chunks()
            os.makedirs(os.path.dirname(CHUNKS_PATH), exist_ok=True)
            with open(CHUNKS_PATH, "w", encoding="utf-8", newline="\n") as f:
                json.dump(chunks, f, ensure_ascii=False, indent=2)
        build_index(
            chunks_path=CHUNKS_PATH,
            chroma_dir=CHROMA_DIR,
            collection_name=COLLECTION_NAME,
        )
    return get_collection(chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME)


def init_session_state() -> None:
    """Initialize Streamlit chat history and pending prompt state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "latest_sources" not in st.session_state:
        st.session_state.latest_sources = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None


def render_sidebar() -> tuple[str, int]:
    """Render institute filter, search settings, corpus overview, and sample prompts."""
    with st.sidebar:
        st.header("Search Settings")
        institute = st.selectbox(
            "Filter by Institute",
            options=["All", *VALID_INSTITUTES],
            index=0,
            help="Restrict retrieval to one IIT's documents, or search across all 4 IITs.",
        )
        top_k = st.slider(
            "Retrieved Chunks (Top-K)",
            min_value=1,
            max_value=8,
            value=5,
            help="Number of top matching document chunks passed to Gemini.",
        )

        st.divider()
        st.subheader("Try a Sample Question")
        for label, q_text in SAMPLE_QUESTIONS:
            if st.button(label, use_container_width=True):
                st.session_state.pending_prompt = q_text

        st.divider()
        with st.expander("Indexed Documents (5 PDFs)"):
            for inst, fname, pages in CORPUS_DOCS:
                st.markdown(f"- **{inst}** — `{fname}` ({pages}p)")

        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.latest_sources = []
            st.rerun()

    return institute, top_k


def render_sources_panel(sources: list[dict]) -> None:
    """Render the retrieved source citations and text excerpts for the latest answer."""
    st.subheader("Sources")
    if not sources:
        st.info(
            "Ask a question to inspect the exact PDF file, page number, "
            "similarity score, and retrieved text used to answer it."
        )
        return

    st.caption(f"Showing top {len(sources)} retrieved chunks for the latest answer:")
    for idx, src in enumerate(sources, start=1):
        title = (
            f"[{idx}] {src['institute']} · {src['source_file']} "
            f"(p.{src['page']}) · sim {src['similarity']:.3f}"
        )
        with st.expander(title, expanded=(idx == 1)):
            st.markdown(
                f"**Institute:** {src['institute']}  \n"
                f"**File:** `{src['source_file']}`  \n"
                f"**Page:** {src['page']}  \n"
                f"**Cosine Similarity:** `{src['similarity']:.3f}`"
            )
            st.text(src["text"])


def process_query(prompt: str, institute: str, top_k: int, collection) -> None:
    """Run grounded RAG Q&A for a user prompt and append the result to chat history."""
    st.session_state.messages.append({"role": "user", "content": prompt})

    try:
        result = answer_question(
            question=prompt,
            top_k=top_k,
            institute=None if institute == "All" else institute,
            model=DEFAULT_MODEL,
            collection=collection,
        )
        answer_text = result["answer"]
        sources = result["sources"]
    except RuntimeError as err:
        answer_text = f"Configuration error: {err}"
        sources = []
    except Exception as err:
        answer_text = f"Error calling Gemini API: {err}"
        sources = []

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer_text,
            "institute_filter": institute,
            "source_count": len(sources),
        }
    )
    st.session_state.latest_sources = sources


def main() -> None:
    st.set_page_config(
        page_title="IIT Rules & Handbooks Chatbot",
        page_icon="🎓",
        layout="wide",
    )
    sync_api_key_from_secrets()
    init_session_state()

    st.title("IIT Rules & Handbooks Chatbot")
    st.caption(
        "Answers strictly from 5 official IIT handbooks/rulebooks (Bombay, Kanpur, Madras, Ropar) "
        "with file & page citations — refuses instead of guessing."
    )

    collection = load_vector_collection()
    institute, top_k = render_sidebar()

    user_input = st.chat_input("Ask a question about IIT rules, attendance, exams, branch change...")
    active_prompt = user_input or st.session_state.pop("pending_prompt", None)
    if active_prompt:
        with st.spinner("Searching handbooks and generating cited answer..."):
            process_query(active_prompt, institute=institute, top_k=top_k, collection=collection)

    col_chat, col_sources = st.columns([3, 2], gap="large")

    with col_chat:
        st.subheader("Chat")
        if not st.session_state.messages:
            st.markdown(
                "Ask a question below or pick a **Sample Question** from the sidebar.\n\n"
                "- **Tip:** Use the **Filter by Institute** dropdown when asking about a specific IIT.\n"
                "- **Verification:** Every answer cites its `(Source: <file>, p.<page>)` and displays the raw text on the right."
            )
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "institute_filter" in msg:
                    st.caption(
                        f"Filter: `{msg['institute_filter']}` · "
                        f"Retrieved chunks: `{msg['source_count']}`"
                    )

    with col_sources:
        render_sources_panel(st.session_state.latest_sources)


if __name__ == "__main__":
    main()
