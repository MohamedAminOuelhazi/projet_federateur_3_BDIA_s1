import os
import json
import argparse
import logging
from pathlib import Path

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("SearchTest")

ROOT = Path(__file__).resolve().parent.parent


def load_env(path):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value.startswith('"') and value.endswith('"'):
            value = value[1:-1]
        elif value.startswith("'") and value.endswith("'"):
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_env(ROOT / ".env")

MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME", "tuncase_cases_bge_m3"
)
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_REST_PORT", "6333"))
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
MAX_LENGTH = int(os.getenv("BGE_MAX_LENGTH", "4096"))
DEVICE = os.getenv("BGE_DEVICE", "auto")

SUBCHUNKS_PATH = ROOT / (
    "chunking/structure_aware/reports/"
    "adaptive_subchunks_v2_2.jsonl"
)
PARENTS_PATH = ROOT / (
    "chunking/structure_aware/reports/"
    "structure_aware_chunks_v2_2.jsonl"
)


def load_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_parent_map():
    if not PARENTS_PATH.exists():
        logger.warning("Fichier des parents non disponible.")
        return {}

    parents = load_jsonl(PARENTS_PATH)
    return {
        p["chunk_id"]: p
        for p in parents
        if p.get("chunk_id")
    }


def get_device():
    if DEVICE.lower() in ("cuda", "cpu"):
        return DEVICE.lower()

    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_search(query, top_k=5):
    device = get_device()

    logger.info("Question : %s", query)
    logger.info("Collection : %s", COLLECTION_NAME)
    logger.info("Modèle : %s", MODEL_NAME)
    logger.info("Device : %s", device)

    client = QdrantClient(
        url=QDRANT_URL,
        host=None if QDRANT_URL else QDRANT_HOST,
        port=None if QDRANT_URL else QDRANT_PORT,
        api_key=QDRANT_API_KEY,
    )

    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=(device == "cuda"),
        device=device,
    )

    encoded = model.encode(
        [query],
        batch_size=1,
        max_length=MAX_LENGTH,
    )
    query_vector = encoded["dense_vecs"][0].tolist()

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )
    results = response.points

    parent_map = load_parent_map()

    print("\n" + "=" * 90)
    print(f"RETRIEVAL VECTORIEL TOP-{top_k}")
    print(f"Collection : {COLLECTION_NAME}")
    print("=" * 90)

    if not results:
        print("Aucun résultat retourné.")
        return

    for rank, res in enumerate(results, 1):
        payload = res.payload or {}

        source = payload.get("source", "N/A")
        doc_id = payload.get("doc_id", "N/A")
        category = payload.get("category", "N/A")
        page_start = payload.get("page_start", payload.get("page", "N/A"))
        page_end = payload.get("page_end", page_start)
        child_id = payload.get("chunk_id", "N/A")
        parent_id = payload.get("parent_chunk_id", "N/A")
        content = payload.get("content", "")

        print(f"\n[RANG {rank}] Score Cosine : {res.score:.4f}")
        print(f"Source      : {source}")
        print(f"Document ID : {doc_id}")
        print(f"Catégorie   : {category}")
        print(f"Pages       : {page_start} - {page_end}")
        print(f"Child ID    : {child_id}")
        print(f"Parent ID   : {parent_id}")
        print("\nEXTRAIT DU SOUS-CHUNK :")
        print(content[:700] if content else "(contenu absent)")

        parent = parent_map.get(parent_id)
        if parent:
            parent_text = parent.get("text", "")
            print("\nCONTEXTE DU CHUNK PARENT :")
            print(parent_text[:700] if parent_text else "(texte parent absent)")
        else:
            print("\nContexte parent non retrouvé.")

        print("-" * 90)

    print("\n" + "=" * 90)
    print(f"Nombre de résultats : {len(results)}")
    print("RECHERCHE TERMINEE")
    print("=" * 90)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test de recherche vectorielle Top-k avec BGE-M3 et Qdrant"
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Question à soumettre au moteur de recherche",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Nombre de résultats à retourner (défaut : 5)",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k doit être supérieur ou égal à 1")

    run_search(args.query, args.top_k)
