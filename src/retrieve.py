import argparse
from typing import Optional

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "iit_rules"
VALID_INSTITUTES = ("IIT Bombay", "IIT Kanpur", "IIT Madras", "IIT Ropar")


def get_collection(
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
):
    """Open the persisted ChromaDB collection with the matching embedding function."""
    client = chromadb.PersistentClient(path=chroma_dir)
    return client.get_collection(
        name=collection_name,
        embedding_function=DefaultEmbeddingFunction(),
    )


def retrieve(
    query: str,
    top_k: int = 5,
    institute: Optional[str] = None,
    min_similarity: float = 0.0,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    collection=None,
) -> list[dict]:
    """Return top-k matching chunks sorted by descending cosine similarity."""
    if collection is None:
        collection = get_collection(
            chroma_dir=chroma_dir, collection_name=collection_name
        )

    where = None
    if institute and institute not in {"All", "None"}:
        where = {"institute": institute}

    raw = collection.query(
        query_texts=[query],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    ids = raw["ids"][0]
    docs = raw["documents"][0]
    metas = raw["metadatas"][0]
    dists = raw["distances"][0]

    results: list[dict] = []
    for chunk_id, text, meta, dist in zip(ids, docs, metas, dists):
        similarity = round(1.0 - float(dist), 4)
        if similarity < min_similarity:
            continue
        results.append(
            {
                "chunk_id": chunk_id,
                "similarity": similarity,
                "institute": meta["institute"],
                "source_file": meta["source_file"],
                "page": int(meta["page"]),
                "chunk_index": int(meta["chunk_index"]),
                "text": text,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the ChromaDB index and inspect the top retrieved chunks."
    )
    parser.add_argument("query", help="Question or search query")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--institute",
        default=None,
        choices=[*VALID_INSTITUTES, "All"],
        help="Optional institute metadata filter",
    )
    parser.add_argument("--min-sim", type=float, default=0.0)
    args = parser.parse_args()

    hits = retrieve(
        query=args.query,
        top_k=args.top_k,
        institute=args.institute,
        min_similarity=args.min_sim,
    )
    if not hits:
        print("No matching chunks found.")
        return

    for rank, hit in enumerate(hits, start=1):
        print(
            f"\n[{rank}] sim={hit['similarity']:.3f} | {hit['institute']} | "
            f"{hit['source_file']} (p.{hit['page']}) | {hit['chunk_id']}"
        )
        preview = hit["text"].replace("\n", " ")
        print(f"    {preview[:260]}{'...' if len(preview) > 260 else ''}")


if __name__ == "__main__":
    main()
