import argparse
import logging

from pathlib import Path

from ragengine.config import Settings
from ragengine.ingestion.chunker import PdfChunker
from ragengine.retrieval.dense import DenseStore, Embedder

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("data/pdfs"))
    parser.add_argument("--show", type=int, default=0, help="print first N chunks")
    args = parser.parse_args()

    pdfs = sorted(args.folder.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {args.folder}")

    settings = Settings()
    chunker, embedder = PdfChunker(settings), Embedder(settings)
    store = DenseStore(settings)
    failed = []
    try:
        for pdf in pdfs:
            try:
                chunks = chunker.process(pdf)
                # Embed before deleting, so a failure keeps the old version.
                vectors = embedder.embed_documents([c.text for c in chunks])
                store.replace_document(pdf.name, chunks, vectors)
            except Exception:
                logger.exception("Failed: %s", pdf.name)
                failed.append(pdf.name)
                continue
            tables = sum(c.has_table for c in chunks)
            print(f"{pdf.name}: {len(chunks)} chunks, {tables} with tables")
            for c in chunks[:args.show]:
                print(f"\n--- #{c.index} pages={c.pages} table={c.has_table}")
                print(c.text)
    finally:
        store.close()
    if failed:
        raise SystemExit(f"Failed files: {failed}")


if __name__ == "__main__":
    main()
