import argparse
import json
import os
import time

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

CHUNKS_PATH = os.path.join("data", "chunks.json")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "iit_rules"


def build_index(
    chunks_path: str = CHUNKS_PATH,
    chroma_dir: str = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 100,
) -> int:
    """Load chunked documents, compute embeddings, and store them in ChromaDB."""
    if not os.path.exists(chunks_path):
        raise FileNotFoundError(
            f"{chunks_path} not found. Run 'python src/chunk_all.py' first."
        )

    with open(chunks_path, encoding="utf-8") as f:
        chunks = json.load(f)

    if not chunks:
        raise ValueError(f"No chunks found in {chunks_path}")

    client = chromadb.PersistentClient(path=chroma_dir)
    embedding_fn = DefaultEmbeddingFunction()

    # Rebuild the collection cleanly so re-chunking never leaves stale IDs behind.
    existing = [c.name for c in client.list_collections()]
    if collection_name in existing:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    start = time.time()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        collection.add(
            ids=[c["chunk_id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "institute": c["institute"],
                    "source_file": c["source_file"],
                    "page": int(c["page"]),
                    "chunk_index": int(c["chunk_index"]),
                    "char_count": int(c["char_count"]),
                }
                for c in batch
            ],
        )
        print(f"Indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")

    elapsed = time.time() - start
    count = collection.count()
    print(
        f"Done! Collection '{collection_name}' has {count} vectors "
        f"in '{chroma_dir}' ({elapsed:.2f}s)."
    )
    return count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed chunks and store them in a persistent ChromaDB collection."
    )
    parser.add_argument("--chunks", default=CHUNKS_PATH)
    parser.add_argument("--chroma-dir", default=CHROMA_DIR)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--batch-size", type=int, default=100)
    args = parser.parse_args()

    build_index(
        chunks_path=args.chunks,
        chroma_dir=args.chroma_dir,
        collection_name=args.collection,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
