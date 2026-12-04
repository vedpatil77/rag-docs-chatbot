import argparse
import os
from typing import Optional

from dotenv import load_dotenv

from retrieve import VALID_INSTITUTES, retrieve

DEFAULT_MODEL = "gemini-3.5-flash-lite"
REFUSAL_TEXT = "I could not find this information in the provided IIT documents."

SYSTEM_INSTRUCTION = f"""You are an academic rules assistant for IIT handbooks and rulebooks.
Follow these rules strictly:
1. Answer ONLY using the provided CONTEXT excerpts. Do NOT use outside knowledge, memory, or assumptions.
2. Check the Institute tag on every excerpt. If the user asks about a specific IIT (for example IIT Bombay or IIT Kharagpur), NEVER answer using rules from a different IIT.
3. Every factual statement in your answer MUST include an inline citation with the exact filename and page number from the excerpt, formatted like (Source: <file>, p.<page>).
4. If the CONTEXT does not explicitly answer the question for the requested institute, or if the specific detail (such as a fine, fee, or policy) is missing, reply ONLY with:
{REFUSAL_TEXT}"""


def format_context(chunks: list[dict]) -> str:
    """Format retrieved chunks into clearly labeled source blocks for the LLM."""
    blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        header = (
            f"[Source {idx}] Institute: {chunk['institute']} | "
            f"File: {chunk['source_file']} | Page: {chunk['page']} | "
            f"Similarity: {chunk['similarity']:.3f}"
        )
        blocks.append(f"{header}\n{chunk['text']}")
    return "\n\n---\n\n".join(blocks)


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    """Combine formatted document excerpts and the user question into one prompt."""
    context = format_context(chunks)
    return (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}\n\n"
        "ANSWER (cite exact File and Page for every claim, or refuse if not found):"
    )


def call_gemini(user_prompt: str, model: str = DEFAULT_MODEL) -> str:
    """Send the grounded prompt to Gemini with temperature=0 for factual consistency."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY not found. Copy .env.example to .env and add your free "
            "Google AI Studio key (https://aistudio.google.com/apikey)."
        )

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
        ),
    )
    return (response.text or "").strip()


def answer_question(
    question: str,
    top_k: int = 5,
    institute: Optional[str] = None,
    min_similarity: float = 0.0,
    model: str = DEFAULT_MODEL,
    collection=None,
    dry_run: bool = False,
) -> dict:
    """Retrieve matching chunks and generate a grounded, cited answer (or refusal)."""
    chunks = retrieve(
        query=question,
        top_k=top_k,
        institute=institute,
        min_similarity=min_similarity,
        collection=collection,
    )

    if not chunks:
        return {
            "question": question,
            "answer": REFUSAL_TEXT,
            "sources": [],
            "refused": True,
            "model": model,
            "prompt": None,
        }

    user_prompt = build_user_prompt(question, chunks)
    if dry_run:
        return {
            "question": question,
            "answer": "[DRY RUN - LLM not called]",
            "sources": chunks,
            "refused": False,
            "model": model,
            "prompt": user_prompt,
        }

    answer = call_gemini(user_prompt, model=model)
    return {
        "question": question,
        "answer": answer,
        "sources": chunks,
        "refused": REFUSAL_TEXT.lower() in answer.lower(),
        "model": model,
        "prompt": user_prompt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask a question over the IIT handbooks with grounded citations."
    )
    parser.add_argument("question", help="Question to answer")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--institute",
        default=None,
        choices=[*VALID_INSTITUTES, "All"],
        help="Optional institute filter",
    )
    parser.add_argument("--min-sim", type=float, default=0.0)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the retrieved context and prompt without calling the Gemini API",
    )
    args = parser.parse_args()

    result = answer_question(
        question=args.question,
        top_k=args.top_k,
        institute=args.institute,
        min_similarity=args.min_sim,
        model=args.model,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        print("=== SYSTEM INSTRUCTION ===")
        print(SYSTEM_INSTRUCTION)
        print("\n=== USER PROMPT ===")
        print(result["prompt"])
        return

    print("\n=== ANSWER ===")
    print(result["answer"])
    print("\n=== RETRIEVED SOURCES ===")
    for idx, src in enumerate(result["sources"], start=1):
        print(
            f"  [{idx}] {src['institute']} | {src['source_file']} p.{src['page']} "
            f"(sim={src['similarity']:.3f})"
        )


if __name__ == "__main__":
    main()
