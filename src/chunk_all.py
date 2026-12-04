import argparse
import json
import os
import re

TEXT_DIR = os.path.join("data", "text")
OUTPUT_PATH = os.path.join("data", "chunks.json")

# Maps each extracted text filename to its institute and original PDF filename.
DOCUMENT_METADATA = {
    "Academic Affairs Secretary.txt": {
        "institute": "IIT Madras",
        "source_file": "Academic Affairs Secretary.pdf",
    },
    "SLC Rulebook (2).txt": {
        "institute": "IIT Madras",
        "source_file": "SLC Rulebook (2).pdf",
    },
    "Handbook of Information AY 2025-26.txt": {
        "institute": "IIT Ropar",
        "source_file": "Handbook of Information AY 2025-26.pdf",
    },
    "Office_order_Code_of_Conduct_405.txt": {
        "institute": "IIT Kanpur",
        "source_file": "Office_order_Code_of_Conduct_405.pdf",
    },
    "UG_RULE_BOOK.txt": {
        "institute": "IIT Bombay",
        "source_file": "UG_RULE_BOOK.pdf",
    },
}

PAGE_SPLIT_RE = re.compile(r"(?:^|\n)===== PAGE (\d+) =====\n")


def clean_page_text(text: str) -> str:
    """Remove PDF header/footer boilerplate and normalize whitespace & bullets."""
    # Normalize additional odd bullet/symbol characters observed in extracted text.
    for odd in ("\uf09f", "\uf0b7", "\u00b7"):
        text = text.replace(odd, "•")

    # Collapse long TOC dot leaders (e.g. '......' or '………') to save tokens.
    text = re.sub(r"[.…]{4,}", "...", text)

    cleaned_lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue

        # Strip recurring PDF navigation/header boilerplate.
        line = re.sub(
            r"^IIT ROPAR // www\.iitrpr\.ac\.in(?:\s+Page\s+\d{1,3})?\s*",
            "",
            line,
        ).strip()
        if not line or line in {"Move to Index"}:
            continue
        if re.fullmatch(r"(?:Page\s+)?\d{1,3}", line):
            continue

        # Collapse runs of internal spaces/tabs while keeping line structure.
        line = re.sub(r"[ \t]{2,}", " ", line)
        cleaned_lines.append(line)

    cleaned = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines into a double newline.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_into_atomic_pieces(
    text: str, chunk_size: int, separators: list[str]
) -> list[tuple[str, str]]:
    """Recursively break text into (piece, join_sep) items each <= chunk_size."""
    if len(text) <= chunk_size:
        return [(text, "\n")] if text else []

    if not separators:
        return [
            (text[i : i + chunk_size], "")
            for i in range(0, len(text), chunk_size)
        ]

    sep = separators[0]
    remaining_seps = separators[1:]
    parts = text.split(sep)

    if len(parts) == 1:
        return split_into_atomic_pieces(text, chunk_size, remaining_seps)

    pieces: list[tuple[str, str]] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= chunk_size:
            pieces.append((part, sep))
        else:
            pieces.extend(split_into_atomic_pieces(part, chunk_size, remaining_seps))
    return pieces


def pack_pieces(pieces: list[tuple[str, str]], chunk_size: int) -> list[str]:
    """Greedily merge adjacent atomic pieces into chunks <= chunk_size."""
    segments: list[str] = []
    current = ""
    for piece, join_sep in pieces:
        if not current:
            current = piece
            continue
        sep = join_sep if join_sep in {"\n\n", "\n", ". ", " "} else "\n"
        candidate = f"{current}{sep}{piece}"
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            segments.append(current)
            current = piece

    if current:
        segments.append(current)
    return segments


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> list[str]:
    """Split page text into overlapping chunks without crossing page boundaries."""
    if not text:
        return []
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    separators = ["\n\n", "\n", ". ", " ", ""]
    atomic_pieces = split_into_atomic_pieces(text, chunk_size, separators)
    base_segments = pack_pieces(atomic_pieces, chunk_size)

    if chunk_overlap <= 0 or len(base_segments) <= 1:
        return base_segments

    chunks: list[str] = []
    for idx, seg in enumerate(base_segments):
        if idx == 0:
            chunks.append(seg)
            continue

        prev = base_segments[idx - 1]
        tail = prev[-chunk_overlap:].lstrip()
        # Trim partial leading word in overlap when possible.
        if " " in tail and len(prev) > chunk_overlap:
            tail = tail.split(" ", 1)[1]

        combined = f"{tail}\n{seg}".strip() if tail else seg
        if len(combined) > chunk_size:
            # Keep full current segment; shorten overlap prefix to stay within chunk_size.
            max_tail = chunk_size - len(seg) - 1
            if max_tail > 20:
                short_tail = prev[-max_tail:].lstrip()
                if " " in short_tail:
                    short_tail = short_tail.split(" ", 1)[1]
                combined = f"{short_tail}\n{seg}".strip() if short_tail else seg
            else:
                combined = seg
        chunks.append(combined)

    return chunks


def parse_pages(full_text: str) -> list[tuple[int, str]]:
    """Parse '===== PAGE N =====' markers into ordered (page_number, raw_text) pairs."""
    parts = PAGE_SPLIT_RE.split(full_text)
    pages: list[tuple[int, str]] = []
    for i in range(1, len(parts), 2):
        page_num = int(parts[i])
        page_body = parts[i + 1]
        pages.append((page_num, page_body))
    return pages


def build_chunks(
    text_dir: str = TEXT_DIR,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> list[dict]:
    """Clean all extracted text files and split them page-by-page into chunks with metadata."""
    all_chunks: list[dict] = []

    for filename in sorted(os.listdir(text_dir)):
        if not filename.endswith(".txt"):
            continue
        if filename not in DOCUMENT_METADATA:
            raise KeyError(f"Missing institute mapping for {filename}")

        meta = DOCUMENT_METADATA[filename]
        file_stem = os.path.splitext(meta["source_file"])[0]
        path = os.path.join(text_dir, filename)
        with open(path, encoding="utf-8") as f:
            raw_text = f.read()

        for page_num, page_body in parse_pages(raw_text):
            cleaned = clean_page_text(page_body)
            if not cleaned:
                continue

            page_chunks = chunk_text(
                cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
            for idx, content in enumerate(page_chunks):
                all_chunks.append(
                    {
                        "chunk_id": f"{file_stem}__p{page_num}_c{idx}",
                        "institute": meta["institute"],
                        "source_file": meta["source_file"],
                        "page": page_num,
                        "chunk_index": idx,
                        "char_count": len(content),
                        "text": content,
                    }
                )

    return all_chunks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean extracted IIT texts and split them into page-aware chunks."
    )
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=150)
    parser.add_argument("--out", default=OUTPUT_PATH)
    args = parser.parse_args()

    chunks = build_chunks(
        chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    by_file: dict[str, list[int]] = {}
    for ch in chunks:
        by_file.setdefault(ch["source_file"], []).append(ch["char_count"])

    print(f"Total chunks: {len(chunks)} -> {args.out}")
    for source_file, lengths in by_file.items():
        avg_len = sum(lengths) / len(lengths)
        print(
            f"  {source_file}: {len(lengths)} chunks "
            f"(min={min(lengths)}, avg={avg_len:.0f}, max={max(lengths)} chars)"
        )


if __name__ == "__main__":
    main()
