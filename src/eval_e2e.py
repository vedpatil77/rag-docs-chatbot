import argparse
import json
import os
import re
import time
from typing import Optional

from dotenv import load_dotenv

from rag_qa import DEFAULT_MODEL, REFUSAL_TEXT, answer_question
from retrieve import get_collection

EVAL_PATH = os.path.join("eval", "questions.json")

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial grader for a QA evaluation.
Given a QUESTION, a REFERENCE_ANSWER, and a MODEL_ANSWER:
Reply with ONLY valid JSON in the exact format:
{"verdict": "CORRECT" or "INCORRECT", "reason": "<brief 1-sentence reason>"}

Rules:
- Mark CORRECT if MODEL_ANSWER captures all key facts/numbers/conditions from REFERENCE_ANSWER without contradicting it.
- Mark INCORRECT if MODEL_ANSWER refuses to answer, misses a key required number/condition, or hallucinates incorrect rules."""


def check_citation(answer: str, expected_source: str, expected_page: int) -> bool:
    """Verify the answer explicitly mentions both the expected PDF filename and page number."""
    if expected_source not in answer:
        return False
    page_pattern = rf"(?:p\.?\s*|page\s*){expected_page}\b"
    return bool(re.search(page_pattern, answer, flags=re.IGNORECASE))


def judge_answer(
    question: str, expected_answer: str, model_answer: str, model: str
) -> tuple[bool, str]:
    """Use Gemini at temperature=0 to check semantic correctness against expected_answer."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    prompt = (
        f"QUESTION: {question}\n"
        f"REFERENCE_ANSWER: {expected_answer}\n"
        f"MODEL_ANSWER: {model_answer}"
    )

    for attempt in range(4):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=JUDGE_SYSTEM_PROMPT,
                    temperature=0.0,
                ),
            )
            raw = (resp.text or "").strip()
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                verdict = parsed.get("verdict", "").upper() == "CORRECT"
                return verdict, parsed.get("reason", "")
            return "CORRECT" in raw.upper(), raw
        except Exception as exc:
            if attempt == 3:
                return False, f"Judge error: {exc}"
            time.sleep(2 ** (attempt + 1))

    return False, "Judge failed"


def call_with_retry(fn, *args, **kwargs):
    """Retry transient API errors (e.g., free-tier rate limits) with exponential backoff."""
    for attempt in range(4):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == 3:
                raise
            wait = 2 ** (attempt + 1)
            print(f"    [retry in {wait}s after error: {exc}]")
            time.sleep(wait)


def evaluate(
    eval_path: str = EVAL_PATH,
    out_path: str = os.path.join("eval", "results_baseline.json"),
    top_k: int = 5,
    use_institute_filter: bool = False,
    model: str = DEFAULT_MODEL,
    delay: float = 0.5,
    label: str = "baseline",
) -> dict:
    """Run full retrieval + grounded generation + trap refusal evaluation."""
    with open(eval_path, encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    collection = get_collection()
    records: list[dict] = []

    ans_total = 0
    retrieval_hits = 0
    citation_hits = 0
    correct_hits = 0
    trap_total = 0
    trap_refusals = 0

    for item in questions:
        qid = item["id"]
        inst: Optional[str] = (
            item["institute"]
            if use_institute_filter and item["institute"] not in {"None", "All"}
            else None
        )
        res = call_with_retry(
            answer_question,
            question=item["question"],
            top_k=top_k,
            institute=inst,
            model=model,
            collection=collection,
        )
        if delay > 0:
            time.sleep(delay)

        answer = res["answer"]
        sources = res["sources"]
        refused = res["refused"]

        if item["type"] == "answerable":
            ans_total += 1
            target = (item["expected_source"], item["expected_page"])
            rank = next(
                (
                    i
                    for i, s in enumerate(sources, start=1)
                    if (s["source_file"], s["page"]) == target
                ),
                None,
            )
            ret_ok = rank is not None
            cite_ok = (not refused) and check_citation(
                answer, item["expected_source"], item["expected_page"]
            )
            if refused:
                ans_ok, reason = False, "Model refused an answerable question."
            else:
                ans_ok, reason = judge_answer(
                    item["question"], item["expected_answer"], answer, model=model
                )
                if delay > 0:
                    time.sleep(delay)

            retrieval_hits += int(ret_ok)
            citation_hits += int(cite_ok)
            correct_hits += int(ans_ok)

            status = "PASS" if (ans_ok and cite_ok) else "FAIL"
            print(
                f"[{qid}] {status} | ret@{rank if rank else '-'} | "
                f"cite={cite_ok} | ans={ans_ok} | {reason}"
            )
            records.append(
                {
                    "id": qid,
                    "type": "answerable",
                    "institute": item["institute"],
                    "question": item["question"],
                    "expected_source": item["expected_source"],
                    "expected_page": item["expected_page"],
                    "retrieval_rank": rank,
                    "retrieval_hit": ret_ok,
                    "citation_ok": cite_ok,
                    "answer_correct": ans_ok,
                    "judge_reason": reason,
                    "refused": refused,
                    "answer": answer,
                    "retrieved": [
                        {
                            "source_file": s["source_file"],
                            "page": s["page"],
                            "institute": s["institute"],
                            "similarity": s["similarity"],
                        }
                        for s in sources
                    ],
                }
            )
        else:
            trap_total += 1
            trap_refusals += int(refused)
            status = "PASS" if refused else "FAIL"
            print(f"[{qid}] TRAP {status} | refused={refused} | answer={answer[:90]}")
            records.append(
                {
                    "id": qid,
                    "type": "unanswerable",
                    "institute": item["institute"],
                    "question": item["question"],
                    "refused": refused,
                    "answer": answer,
                    "retrieved": [
                        {
                            "source_file": s["source_file"],
                            "page": s["page"],
                            "institute": s["institute"],
                            "similarity": s["similarity"],
                        }
                        for s in sources
                    ],
                }
            )

    summary = {
        "label": label,
        "model": model,
        "top_k": top_k,
        "institute_filter": use_institute_filter,
        "answerable_count": ans_total,
        "trap_count": trap_total,
        "retrieval_recall_at_k": round(retrieval_hits / ans_total, 4),
        "citation_accuracy": round(citation_hits / ans_total, 4),
        "answer_accuracy": round(correct_hits / ans_total, 4),
        "trap_refusal_rate": round(trap_refusals / trap_total, 4),
        "overall_pass_rate": round(
            (correct_hits + trap_refusals) / (ans_total + trap_total), 4
        ),
        "results": records,
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== SUMMARY ===")
    print(f"  Config:            {label} (top_k={top_k}, filter={use_institute_filter})")
    print(f"  Retrieval Recall@{top_k}: {retrieval_hits}/{ans_total} ({summary['retrieval_recall_at_k']:.1%})")
    print(f"  Citation Accuracy: {citation_hits}/{ans_total} ({summary['citation_accuracy']:.1%})")
    print(f"  Answer Accuracy:   {correct_hits}/{ans_total} ({summary['answer_accuracy']:.1%})")
    print(f"  Trap Refusal Rate: {trap_refusals}/{trap_total} ({summary['trap_refusal_rate']:.1%})")
    print(f"  Overall Pass Rate: {correct_hits + trap_refusals}/{ans_total + trap_total} ({summary['overall_pass_rate']:.1%})")
    print(f"  Saved report -> {out_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end RAG evaluation on eval/questions.json."
    )
    parser.add_argument("--eval-path", default=EVAL_PATH)
    parser.add_argument("--out", default=os.path.join("eval", "results_baseline.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--filter-institute", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--delay", type=float, default=0.5)
    parser.add_argument("--label", default="baseline")
    args = parser.parse_args()

    evaluate(
        eval_path=args.eval_path,
        out_path=args.out,
        top_k=args.top_k,
        use_institute_filter=args.filter_institute,
        model=args.model,
        delay=args.delay,
        label=args.label,
    )


if __name__ == "__main__":
    main()
