import glob
import os
import pypdfium2 as pdfium

os.makedirs("data/text", exist_ok=True)


def clean(text):
    # make line endings normal
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # remove the hidden hyphenation marker that appears inside words
    text = text.replace("\ufffe", "")
    # turn odd bullet symbols into a normal bullet
    for odd in ["\uf06c", "\u25cf", "\u25cb"]:
        text = text.replace(odd, "•")
    return text


for path in sorted(glob.glob("data/*.pdf")):
    name = os.path.basename(path)
    doc = pdfium.PdfDocument(path)
    pages_text = []
    for i in range(len(doc)):
        text = clean(doc[i].get_textpage().get_text_range())
        pages_text.append(f"\n===== PAGE {i + 1} =====\n{text}")
    full_text = "".join(pages_text)

    out_path = os.path.join("data", "text", name.replace(".pdf", ".txt"))
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(full_text)

    print(f"{name}: {len(doc)} pages, {len(full_text)} characters -> {out_path}")