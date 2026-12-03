import sys
from pypdf import PdfReader

path = sys.argv[1]
page_number = int(sys.argv[2])

reader = PdfReader(path)
text = reader.pages[page_number - 1].extract_text()
print(text[:1000])