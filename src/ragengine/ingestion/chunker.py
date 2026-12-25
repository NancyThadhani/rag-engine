"""PDF -> structure-aware chunks with page provenance."""
import logging
import uuid
from pathlib import Path

from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer
from docling_core.types.doc import DocItemLabel
from transformers import AutoTokenizer

from ragengine.config import Settings
from ragengine.schemas import Chunk

logger = logging.getLogger(__name__)


class MarkdownTableProvider(ChunkingSerializerProvider):
    """Serialize tables as Markdown so rows and columns survive."""

    def get_serializer(self, doc):
        return ChunkingDocSerializer(
            doc=doc, table_serializer=MarkdownTableSerializer()
        )


class PdfChunker:
    def __init__(self, settings: Settings):
        self._add_title = settings.add_document_title
        options = PdfPipelineOptions()
        options.do_ocr = settings.enable_ocr
        options.do_table_structure = True
        self._converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=options)
            }
        )
        tokenizer = HuggingFaceTokenizer(
            tokenizer=AutoTokenizer.from_pretrained(settings.embedding_name),
            max_tokens=settings.chunk_max_tokens,
        )
        self._chunker = HybridChunker(
            tokenizer=tokenizer,
            merge_peers=True,
            repeat_table_header=True,
            serializer_provider=MarkdownTableProvider(),
        )

    def process(self, path: Path) -> list[Chunk]:
        result = self._converter.convert(path)
        if result.status != ConversionStatus.SUCCESS:
            logger.warning("%s parsed with status %s", path.name, result.status)

        chunks: list[Chunk] = []
        for raw in self._chunker.chunk(dl_doc=result.document):
            text = self._chunker.contextualize(chunk=raw).strip()
            if not text:
                continue
            title = path.stem.replace("_", " ")
            if self._add_title:
                text = f"Document: {title}\n{text}"
            items = raw.meta.doc_items
            index = len(chunks)
            chunks.append(Chunk(
                id=str(uuid.uuid5(
                    uuid.NAMESPACE_URL, f"{path.name}:{index}:{text}"
                )),
                source=path.name,
                index=index,
                text=text,
                pages=sorted({p.page_no for i in items for p in i.prov}),
                headings=list(raw.meta.headings or []),
                has_table=any(i.label == DocItemLabel.TABLE for i in items),
            ))

        if not chunks:
            raise ValueError(
                f"No text found in {path.name}. If it is scanned, "
                "set RAG_ENABLE_OCR=true."
            )
        return chunks
