"""Print the original PDF text behind each benchmark answer for human review."""
import json
from pathlib import Path

import pypdfium2 as pdfium

# One search term per line of eval/golden.jsonl, in the same order.
TERMS = [
    "38.37", "DGCX", "2,287", "928", "32.8", "Aareal", "48.3", "Crocs",
    "16,359", "13.6%", "38.28", "3.6", "1,929,220", "1%-2%", "14-Oct",
    "Rezolve", "241", "Most Influential", "Gemini Experience", "Porsche",
    "Mistral", "NTN", "Constellation", "Magic Quadrant",
]


def read_pages(path: Path) -> list[str]:
    pdf = pdfium.PdfDocument(path)
    pages = []
    for page in pdf:
        text = page.get_textpage().get_text_bounded()
        text = text.replace("\u2013", "-").replace("\ufffe", "")
        pages.append(" ".join(text.split()))
    return pages


golden = [
    json.loads(line)
    for line in Path("eval/golden.jsonl").read_text("utf-8").splitlines()
    if line.strip()
]
cache = {}
for number, (item, term) in enumerate(zip(golden, TERMS, strict=True), start=1):
    source = item["source"]
    if source not in cache:
        cache[source] = read_pages(Path("data/pdfs") / source)
    pages = cache[source]
    found = [n for n, text in enumerate(pages, start=1) if term in text]
    missing = set(item["gold_pages"]) - set(found)
    print(f"\n{'CHECK' if missing else 'FOUND'} {number}. {item['question']}")
    print(f"  Answer: {item['reference']}")
    print(f"  {source}: expected {item['gold_pages']}, '{term}' is on {found}")
    for page in item["gold_pages"]:
        text = pages[page - 1]
        at = text.find(term)
        if at >= 0:
            print(f"  p.{page}: ...{text[max(0, at - 150):at + 200]}...")