import argparse
import json
import os
from typing import Optional

from retrieve import get_collection, retrieve

EVAL_PATH = os.path.join("eval", "questions.json")


def evaluate_mode(
    answerable: list[dict],
    collection,
    top_k: int = 5,
    use_institute_filter: bool = False,
) -> dict:
    """Measure Recall@1, Recall@3, Recall@K, and MRR for answerable questions."""
    hits_at_1 = 0
    hits_at_3 = 0
    hits_at_k = 0
    reciprocal_ranks: list[float] = []
    details: list[dict] = []

    for item in answerable:
        inst: Optional[str] = item["institute"] if use_institute_filter else None
        results = retrieve(
            query=item["question"],
            top_k=top_k,
            institute=inst,
            collection=collection,
        )

        target = (item["expected_source"], item["expected_page"])
        found_rank: Optional[int] = None
        for idx, hit in enumerate(results, start=1):
            if (hit["source_file"], hit["page"]) == target:
                found_rank = idx
                break

        if found_rank is not None:
            if found_rank == 1:
                hits_at_1 += 1
            if found_rank <= 3:
                hits_at_3 += 1
            hits_at_k += 1
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)

        details.append(
            {
                "id": item["id"],
                "expected": f"{item['expected_source']} p.{item['expected_page']}",
                "rank": found_rank,
                "top1": (
                    f"{results[0]['source_file']} p.{results[0]['page']} "
                    f"(sim={results[0]['similarity']:.3f})"
                    if results
                    else "NONE"
                ),
            }
        )

    total = len(answerable)
    return {
        "total": total,
        "recall_at_1": hits_at_1 / total,
        "recall_at_3": hits_at_3 / total,
        "recall_at_k": hits_at_k / total,
        "mrr": sum(reciprocal_ranks) / total,
        "details": details,
    }


def inspect_traps(traps: list[dict], collection, top_k: int = 3) -> None:
    """Print top retrieved chunks & similarities for unanswerable trap questions."""
    print("\n=== Trap Questions (Unfiltered vs Institute-Filtered) ===")
    for item in traps:
        inst = item["institute"] if item["institute"] != "None" else None
        unfiltered = retrieve(item["question"], top_k=top_k, collection=collection)
        filtered = (
            retrieve(item["question"], top_k=top_k, institute=inst, collection=collection)
            if inst
            else []
        )

        top_u = unfiltered[0] if unfiltered else None
        u_str = (
            f"{top_u['institute']} | {top_u['source_file']} p.{top_u['page']} "
            f"(sim={top_u['similarity']:.3f})"
            if top_u
            else "NONE"
        )
        print(f"  [{item['id']}] {item['question']}")
        print(f"       Unfiltered top-1: {u_str}")
        if filtered:
            top_f = filtered[0]
            print(
                f"       Filtered ({inst}) top-1: "
                f"{top_f['source_file']} p.{top_f['page']} (sim={top_f['similarity']:.3f})"
            )


def print_report(label: str, metrics: dict, top_k: int) -> None:
    """Display aggregate retrieval metrics and per-question rank breakdown."""
    total = metrics["total"]
    print(f"\n=== {label} ({total} answerable questions) ===")
    print(
        f"  Recall@1: {metrics['recall_at_1']:.1%} | "
        f"Recall@3: {metrics['recall_at_3']:.1%} | "
        f"Recall@{top_k}: {metrics['recall_at_k']:.1%} | "
        f"MRR: {metrics['mrr']:.3f}"
    )
    for row in metrics["details"]:
        status = f"HIT@{row['rank']}" if row["rank"] else "MISS   "
        print(
            f"  [{row['id']}] {status} | expected={row['expected']} | "
            f"top1={row['top1']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ChromaDB retrieval quality against eval/questions.json."
    )
    parser.add_argument("--eval-path", default=EVAL_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    with open(args.eval_path, encoding="utf-8") as f:
        questions = json.load(f)["questions"]

    answerable = [q for q in questions if q["type"] == "answerable"]
    traps = [q for q in questions if q["type"] == "unanswerable"]

    collection = get_collection()

    unfiltered = evaluate_mode(
        answerable, collection, top_k=args.top_k, use_institute_filter=False
    )
    filtered = evaluate_mode(
        answerable, collection, top_k=args.top_k, use_institute_filter=True
    )

    print_report("Unfiltered Search (All Institutes)", unfiltered, args.top_k)
    print_report("Institute-Filtered Search", filtered, args.top_k)
    inspect_traps(traps, collection, top_k=3)


if __name__ == "__main__":
    main()
