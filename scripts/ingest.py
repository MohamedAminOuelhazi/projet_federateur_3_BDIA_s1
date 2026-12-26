"""Extract the Arabic companies code, chunk by article/page, and index in Qdrant."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz
from qdrant_client import QdrantClient, models

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "raw" / "Code des sociétés commerciales arabe.pdf"
DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION_NAME", "tuncase_cases_bge_m3")
DEFAULT_MODEL = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
LOG = logging.getLogger("tuncase.ingest")

_BIDI_CONTROLS = dict.fromkeys(
    map(ord, "\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
)
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_ORDINALS = {
    "الأول": "1",
    "الأولى": "1",
    "الثاني": "2",
    "الثانية": "2",
    "الثالث": "3",
    "الثالثة": "3",
    "الرابع": "4",
    "الرابعة": "4",
    "الخامس": "5",
    "الخامسة": "5",
}
_ARTICLE_RE = re.compile(
    r"^\s*(?:[()\-–—ـ]*\s*)?(?:ال)?فصل\s*(?:[()\-–—ـ]*\s*)"
    r"(?P<number>\d+|الأول|الأولى|الثاني|الثانية|الثالث|الثالثة|الرابع|الرابعة|الخامس|الخامسة)\b",
    re.IGNORECASE,
)
_REVERSED_ARTICLE_RE = re.compile(r"^\s*(?:[()\-–—ـ]*\s*)?(?P<number>\d+)\s+فصل\s*(?:ال|لا)\b")


@dataclass(frozen=True)
class TextSegment:
    page: int
    article_number: str
    text: str


@dataclass(frozen=True)
class TextChunk:
    page: int
    article_number: str
    chunk_index: int
    text: str


def clean_text(text: str) -> str:
    """Normalize PDF control characters without transliterating Arabic text."""
    text = unicodedata.normalize("NFKC", text).translate(_BIDI_CONTROLS).translate(_DIGITS)
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def find_article_number(line: str) -> str | None:
    match = _ARTICLE_RE.search(line)
    if not match:
        # Some PDF text layers place the number before the Arabic heading words.
        match = _REVERSED_ARTICLE_RE.search(line)
    if not match:
        return None
    value = match.group("number").strip()
    return _ORDINALS.get(value, value)


def extract_segments(pdf_path: Path) -> list[TextSegment]:
    """Extract page-aware segments while carrying article context across pages."""
    segments: list[TextSegment] = []
    current_article = "unknown"
    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document, start=1):
            # Keep the PDF content-stream order: geometric sorting reverses Arabic words.
            page_text = clean_text(page.get_text("text", sort=False))
            page_text = re.sub(
                r"(?m)^\s*((?:ال)?فصل)\s*\n\s*([0-9٠-٩۰-۹]+)",
                r"\1 \2",
                page_text,
            )
            if not page_text:
                LOG.warning("Page %s has no extractable text; skipped.", page_index)
                continue

            previous_article = current_article
            segment_article = "unknown"
            saw_article_heading = False
            segment_lines: list[str] = []
            for line in page_text.splitlines():
                detected = find_article_number(line)
                if detected is not None:
                    if segment_lines:
                        body = "\n".join(segment_lines).strip()
                        if body:
                            segments.append(TextSegment(page_index, segment_article, body))
                    current_article = detected
                    segment_article = detected
                    saw_article_heading = True
                    segment_lines = [line.strip()]
                else:
                    segment_lines.append(line.strip())

            body = "\n".join(segment_lines).strip()
            if body:
                article_for_tail = segment_article if saw_article_heading else previous_article
                segments.append(TextSegment(page_index, article_for_tail, body))
    return segments


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split by character budget, preferring paragraph/sentence boundaries."""
    if size < 1 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size.")
    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            floor = start + int(size * 0.65)
            boundary = max(
                text.rfind("\n", floor, end),
                text.rfind("۔", floor, end),
                text.rfind(".", floor, end),
            )
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


def create_chunks(segments: list[TextSegment], size: int, overlap: int) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    for segment in segments:
        for index, chunk in enumerate(split_text(segment.text, size, overlap)):
            chunks.append(TextChunk(segment.page, segment.article_number, index, chunk))
    return chunks


def load_embedder(model_name: str) -> Any:
    # Keep --dry-run usable without importing the ML stack.
    os.environ["USE_TF"] = "0"
    os.environ["HF_HOME"] = os.getenv("MODEL_CACHE_DIR", str(ROOT / ".cache" / "huggingface"))
    from sentence_transformers import SentenceTransformer

    device = os.getenv("BGE_DEVICE", "auto").strip()
    kwargs: dict[str, Any] = {}
    if device and device.lower() != "auto":
        kwargs["device"] = device
    LOG.info("Loading embedding model %s", model_name)
    return SentenceTransformer(model_name, **kwargs)


def ensure_collection(client: QdrantClient, collection: str, vector_size: int) -> None:
    names = {item.name for item in client.get_collections().collections}
    if collection in names:
        info = client.get_collection(collection)
        current = info.config.params.vectors
        current_size = current.size if hasattr(current, "size") else None
        if current_size is not None and current_size != vector_size:
            raise ValueError(
                f"Collection {collection!r} has vector size {current_size}; "
                f"model requires {vector_size}. Choose another collection or recreate it explicitly."
            )
        LOG.info("Using existing collection %s", collection)
        return
    client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(size=vector_size, distance=models.Distance.COSINE),
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
    )
    client.create_payload_index(collection, "article_number", models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(collection, "page", models.PayloadSchemaType.INTEGER)
    LOG.info("Created collection %s with %s-dimensional cosine vectors", collection, vector_size)


def point_id(doc_id: str, chunk: TextChunk) -> str:
    digest = hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
    key = f"{doc_id}:{chunk.page}:{chunk.article_number}:{chunk.chunk_index}:{digest}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def ingest(
    pdf_path: Path,
    host: str,
    port: int,
    collection: str,
    model_name: str,
    batch_size: int,
    chunk_size: int,
    overlap: int,
    recreate_collection: bool,
) -> int:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Source PDF does not exist: {pdf_path}")
    segments = extract_segments(pdf_path)
    chunks = create_chunks(segments, chunk_size, overlap)
    if not chunks:
        raise ValueError(f"No extractable text found in {pdf_path}")

    LOG.info(
        "Extracted %s page/article segments and %s chunks from %s",
        len(segments),
        len(chunks),
        pdf_path.name,
    )
    embedder = load_embedder(model_name)
    vector_size = int(embedder.get_sentence_embedding_dimension())
    client = QdrantClient(host=host, port=port, timeout=60)
    if recreate_collection and collection in {
        item.name for item in client.get_collections().collections
    }:
        LOG.warning(
            "Deleting collection %s because --recreate-collection was requested", collection
        )
        client.delete_collection(collection_name=collection)
    ensure_collection(client, collection, vector_size)

    doc_id = pdf_path.stem
    total = len(chunks)
    for offset in range(0, total, batch_size):
        batch = chunks[offset : offset + batch_size]
        vectors = embedder.encode(
            [chunk.text for chunk in batch],
            batch_size=min(batch_size, len(batch)),
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        points = []
        for chunk, vector in zip(batch, vectors, strict=True):
            if chunk.page > 1 and chunk.article_number == "unknown":
                continue
            payload = {
                "doc_id": doc_id,
                "source": pdf_path.name,
                "document_section": "issuing_law" if chunk.page == 1 else "code",
                "page": chunk.page,
                "article_number": chunk.article_number,
                "chunk_index": chunk.chunk_index,
                "category": "tunisian_commercial_companies_code",
                "language": "ar",
                "content": chunk.text,
                "char_count": len(chunk.text),
            }
            points.append(
                models.PointStruct(
                    id=point_id(doc_id, chunk), vector=vector.tolist(), payload=payload
                )
            )
        if points:
            client.upsert(collection_name=collection, points=points, wait=True)
        LOG.info("Indexed %s/%s chunks", min(offset + len(batch), total), total)

    LOG.info("Ingestion finished: %s chunks indexed in %s", total, collection)
    return total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Arabic code PDF")
    parser.add_argument("--host", default=os.getenv("QDRANT_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("QDRANT_REST_PORT", "6333")))
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("INGEST_BATCH_SIZE", "64")))
    parser.add_argument(
        "--chunk-size", type=int, default=int(os.getenv("INGEST_CHUNK_SIZE_CHARS", "1800"))
    )
    parser.add_argument(
        "--overlap", type=int, default=int(os.getenv("INGEST_CHUNK_OVERLAP_CHARS", "240"))
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Extract and count chunks without loading embeddings or contacting Qdrant",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        help="Delete and rebuild only the target collection before indexing",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    if args.dry_run:
        source = args.source.resolve()
        segments = extract_segments(source)
        chunks = create_chunks(segments, args.chunk_size, args.overlap)
        articles = {chunk.article_number for chunk in chunks if chunk.article_number != "unknown"}
        unknown_chunks = sum(chunk.article_number == "unknown" for chunk in chunks)
        print(f"Source: {source}")
        print(f"Page/article segments: {len(segments)}")
        print(f"Chunks: {len(chunks)}")
        print(f"Detected article labels: {len(articles)}")
        print(f"Chunks without detected article: {unknown_chunks}")
        return
    ingest(
        pdf_path=args.source.resolve(),
        host=args.host,
        port=args.port,
        collection=args.collection,
        model_name=args.model,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        recreate_collection=args.recreate_collection,
    )


if __name__ == "__main__":
    main()
