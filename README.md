# IIT Rules & Handbooks RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers student questions strictly from official IIT rulebooks and handbooks, cites the exact source PDF and page number for every claim, and refuses instead of guessing when information is missing.

**Live Demo:** https://rag-docs-chatbot-5mwrfdshwecsw3u4kfzuqg.streamlit.app/

![IIT Rules & Handbooks Chatbot Demo](assets/demo.png)

---

## Key Capabilities

- **Strictly Grounded Answers with Citations**: Every factual claim includes `(Source: <file>, p.<page>)` backed by a live **Sources** panel displaying the institute, PDF filename, page number, cosine similarity score, and raw retrieved text.
- **Hallucination & Cross-Institute Refusal**: Excerpts are explicitly tagged with their institute (`IIT Bombay`, `IIT Kanpur`, `IIT Madras`, `IIT Ropar`), and Gemini is instructed (`temperature=0.0`) to reply `"I could not find this information in the provided IIT documents."` when the requested institute or policy detail is missing.
- **Institute Metadata Filtering**: Users can filter ChromaDB vector search to a single IIT or search across all four institutes.
- **Zero-Paid-Infra Embeddings**: Uses ChromaDB's local ONNX `all-MiniLM-L6-v2` embeddings (`DefaultEmbeddingFunction`) and Gemini's free tier (`gemini-3.5-flash-lite`), plus automatic index rebuild from `data/text/` if `chroma_db/` is absent on a fresh clone.

---

## Architecture

```mermaid
flowchart LR
    subgraph Offline Indexing
        A["5 Official IIT PDFs<br/>(data/*.pdf)"] -->|pypdfium2<br/>src/extract_all.py| B["Page-Marked Text<br/>(data/text/*.txt)"]
        B -->|Header Cleaning +<br/>800/150 Chunking<br/>src/chunk_all.py| C["578 Page-Aware Chunks<br/>(data/chunks.json)"]
        C -->|ONNX all-MiniLM-L6-v2<br/>src/build_index.py| D[("ChromaDB<br/>Cosine Index<br/>(chroma_db/)")]
    end

    subgraph Online Query & UI
        U["User Question +<br/>Institute Filter<br/>(app.py)"] -->|Top-K Vector Search<br/>src/retrieve.py| D
        D -->|Top-K Labeled Excerpts| E["Grounded Prompt +<br/>Gemini 3.5 Flash-Lite<br/>src/rag_qa.py"]
        E -->|Cited Answer or Refusal| U
        D -->|Source Cards + Similarity| U
    end
```

---

## Dataset

5 official documents across 4 IITs (**181 pages total**, **578 chunks** at `chunk_size=800`, `chunk_overlap=150`):

| Institute | Document | Pages | Chunks | Source Link |
|---|---|---:|---:|---|
| **IIT Bombay** | `UG_RULE_BOOK.pdf` | 52 | 190 | [IIT Bombay Academic Rules](https://acad.iitb.ac.in/sites/default/files/UG_RULE_BOOK.pdf) |
| **IIT Kanpur** | `Office_order_Code_of_Conduct_405.pdf` | 1 | 3 | [IIT Kanpur DoAA Office Order](https://www.iitk.ac.in/doaa/data/Office_order_Code_of_Conduct_405.pdf) |
| **IIT Madras** | `Academic Affairs Secretary.pdf` | 28 | 72 | [IITM DoST Student Policies](https://dost.iitm.ac.in/student-policies-top) |
| **IIT Madras** | `SLC Rulebook (2).pdf` | 12 | 26 | [IITM DoST Student Policies](https://dost.iitm.ac.in/student-policies-top) |
| **IIT Ropar** | `Handbook of Information AY 2025-26.pdf` | 88 | 287 | [IIT Ropar UG Handbook](https://www.iitrpr.ac.in/downloads/sites/default/files/Handbook%20of%20Information%20AY%202025-26.pdf) |

> Raw PDFs are gitignored (`data/*.pdf`); extracted page-marked text files (`data/text/*.txt`) are included so anyone can rebuild the vector index locally without re-downloading PDFs.

---

## Measured Evaluation Results

Evaluated against [eval/questions.json](eval/questions.json), a benchmark of **21 questions**:
- **16 answerable questions** (`q01`–`q16`) spanning all 5 PDFs and all 4 IITs, each paired with an `expected_source`, `expected_page`, and `expected_answer`.
- **5 unanswerable trap questions** (`t01`–`t05`), including an out-of-corpus institute (`IIT Kharagpur`), a near-miss topic (`Nalanda Library` overdue fines, where the library is described without fines), and a cross-institute trap (`ragging punishment at IIT Bombay`, where ragging rules appear only in IIT Ropar's handbook).

### 1. Cleaning & Chunk-Size Ablation (Retrieval)

Fixing a header-cleaning bug (where `IIT ROPAR // www.iitrpr.ac.in Page <N>` appeared on a single line across 45 pages and biased top-1 matches) and comparing chunk sizes (`600/120`, `800/150`, `1000/200`) via `src/eval_retrieval.py`:

| Config | Chunks | Unfiltered R@1 / R@5 | Unfiltered MRR | Institute-Filtered R@1 / R@5 | Filtered MRR |
|---|---:|---|---|---|---|
| Baseline (`800/150`, old cleaner) | 579 | 87.5% / 93.8% | 0.906 | 87.5% / 93.8% | 0.906 |
| Clean `600/120` | 753 | 81.2% / 100.0% | 0.891 | 87.5% / 100.0% | 0.922 |
| **Clean `800/150` (Selected)** | **578** | **87.5% / 100.0%** | **0.938** | **93.8% / 100.0%** | **0.969** |
| Clean `1000/200` | 473 | 75.0% / 100.0% | 0.865 | 81.2% / 100.0% | 0.906 |

### 2. End-to-End Pipeline Evaluation (`top_k=5`, Unfiltered)

Measured via `src/eval_e2e.py` using `gemini-3.5-flash-lite` (`temperature=0.0`) with unfiltered search across all 4 institutes:

| Metric | Baseline ([results_baseline.json](eval/results_baseline.json)) | Tuned ([results_tuned.json](eval/results_tuned.json)) |
|---|---|---|
| **Retrieval Recall@5** | 15/16 (93.8%) | **16/16 (100.0%)** |
| **Answer Accuracy** | 15/16 (93.8%) | **16/16 (100.0%)** |
| **Citation Accuracy** | 15/16 (93.8%) | 15/16 (93.8%) |
| **Trap Refusal Rate** | 5/5 (100.0%) | **5/5 (100.0%)** |
| **Overall Pass Rate** (Answer + Trap) | 20/21 (95.2%) | **21/21 (100.0%)** |

---

## Engineering Notes & Limitations

- **PDF Extraction (`pypdf` → `pypdfium2`)**: Initial inspection showed `pypdf` extracted broken/garbled text on `SLC Rulebook (2).pdf`, so extraction was switched to `pypdfium2` (`src/extract_all.py`).
- **Page-Boundary Chunking**: Splitting strictly within each `===== PAGE N =====` block guarantees every chunk maps to a single PDF page for accurate citations, at the cost of not merging a single sentence that spans a page break.
- **Duplicate Rule Sections (`q06` Citation Nuance)**: On `q06` (Placement & Internship Cell eligibility in `Academic Affairs Secretary.pdf`), the exact same eligibility criteria block is printed on both `p.9` and `p.15` (CDC). Because `p.15` scored slightly higher (`0.774` vs `0.772`), Gemini answered correctly (`100%` Answer Accuracy) while citing `p.15` instead of `p.9` (`93.8%` Citation Accuracy).
- **Single-Turn Q&A & Static Snapshots**: Each query retrieves independently (no multi-turn coreference rewriting yet), and answers reflect the included PDF versions rather than live institute Senate updates.
- **Evaluation Scope**: The 21-question suite was authored from the 5 documents and graded by an LLM judge (`temperature=0.0`), with every per-question verdict logged in [eval/results_tuned.json](eval/results_tuned.json).

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/vedpatil77/rag-docs-chatbot.git
cd rag-docs-chatbot
python -m venv venv

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
# macOS / Linux
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Add your free Gemini API key

Get a key from [Google AI Studio](https://aistudio.google.com/apikey), copy `.env.example` to `.env`, and add it:

```bash
cp .env.example .env
# Edit .env and set: GEMINI_API_KEY=your_real_key
```

### 3. Build chunks & vector index (optional — `app.py` auto-builds if missing)

```bash
python src/chunk_all.py
python src/build_index.py
```

### 4. Launch the Streamlit app

```bash
streamlit run app.py
```

### 5. Run CLI Q&A or evaluation scripts

```bash
# Ask a question from the terminal
python src/rag_qa.py "At IIT Bombay, what happens if a student misses one of the first three lectures of a course?"

# Run retrieval-only benchmark (free, local)
python src/eval_retrieval.py

# Run full end-to-end evaluation
python src/eval_e2e.py --label clean_800_150 --out eval/results_tuned.json --delay 1.0
```

---

## Project Structure

```text
rag-docs-chatbot/
├── app.py                     # Streamlit web app (chat UI, institute filter, Sources panel)
├── requirements.txt
├── .env.example
├── assets/
│   └── demo.png               # Streamlit UI screenshot
├── data/
│   ├── SOURCES.md             # Official source URLs for the 5 PDFs
│   └── text/                  # Extracted page-marked text files
├── eval/
│   ├── questions.json         # 16 answerable + 5 unanswerable trap questions
│   ├── results_baseline.json  # Baseline E2E evaluation report
│   └── results_tuned.json     # Tuned E2E evaluation report
└── src/
    ├── check_pdfs.py          # Day 1 PDF text readability check
    ├── peek.py                # Day 1 single-page inspector
    ├── extract_all.py         # PDF -> data/text/*.txt with page markers
    ├── chunk_all.py           # Header cleaning + page-aware recursive chunker
    ├── build_index.py         # Embeds chunks into persistent ChromaDB index
    ├── retrieve.py            # Vector search + institute metadata filtering
    ├── rag_qa.py              # Grounded Gemini Q&A pipeline with citations & refusal
    ├── eval_retrieval.py      # Retrieval Recall@K & MRR benchmark
    └── eval_e2e.py            # End-to-end retrieval, citation, answer & trap benchmark
```
