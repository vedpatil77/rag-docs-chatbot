from pypdf import PdfReader
import glob, os

for path in sorted(glob.glob("data/*.pdf")):
    reader = PdfReader(path)
    counts = [len(p.extract_text() or "") for p in reader.pages]
    low_pages = [i + 1 for i, c in enumerate(counts) if c < 100]
    print(f"{os.path.basename(path)}: {len(reader.pages)} pages, "
          f"{sum(counts)} chars, low-text pages: {low_pages}")