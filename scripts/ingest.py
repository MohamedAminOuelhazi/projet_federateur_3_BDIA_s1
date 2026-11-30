import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import torch
from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient, models


# ============================================================
# 1. CONFIGURATION ET CHARGEMENT DU .ENV
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / ".env"


def load_env(path):
    """Charge les variables du fichier .env sans dependance externe."""
    if not path.exists():
        raise FileNotFoundError(f"Fichier .env introuvable : {path}")

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()

        if " #" in value:
            value = value.split(" #", 1)[0].rstrip()

        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]

        os.environ.setdefault(key, value)


load_env(ENV_PATH)

SUBCHUNKS_PATH = (
    ROOT / "chunking" / "structure_aware" / "reports"
    / "adaptive_subchunks_v2_2.jsonl"
)

PARENTS_PATH = (
    ROOT / "chunking" / "structure_aware" / "reports"
    / "structure_aware_chunks_v2_2.jsonl"
)

MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
VECTOR_SIZE = int(os.getenv("QDRANT_VECTOR_SIZE", "1024"))
DISTANCE_NAME = os.getenv("QDRANT_DISTANCE", "Cosine")

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "tuncase_cases_bge_m3"
)

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_REST_PORT", "6333"))
QDRANT_URL = os.getenv(
    "QDRANT_URL",
    f"http://{QDRANT_HOST}:{QDRANT_PORT}"
)
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

MAX_LENGTH = int(os.getenv("BGE_MAX_LENGTH", "4096"))
ENCODE_BATCH_SIZE = 1
UPSERT_BATCH_SIZE = 64

DEVICE_SETTING = os.getenv("BGE_DEVICE", "auto").lower()


# ============================================================
# 2. CHARGEMENT DES FICHIERS JSONL
# ============================================================

def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    records = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON invalide ligne {line_number}: {exc}"
                ) from exc

    return records


# ============================================================
# 3. VALIDATION DES DONNEES ET RELATIONS PARENT-ENFANT
# ============================================================

def validate_data(children, parents):
    print("\nVALIDATION DES DONNEES")
    print("=" * 65)

    parent_map = {}

    for parent in parents:
        parent_id = parent.get("chunk_id")

        if not parent_id or parent_id in parent_map:
            raise ValueError(
                f"Identifiant parent absent ou duplique : {parent_id}"
            )

        parent_map[parent_id] = parent

    child_ids = set()
    referenced_parents = set()

    for child in children:
        required = [
            "chunk_id",
            "parent_chunk_id",
            "doc_id",
            "source",
            "text"
        ]

        for field in required:
            if child.get(field) is None:
                raise ValueError(
                    f"Champ {field} absent : {child.get('chunk_id')}"
                )

        if not child["text"].strip():
            raise ValueError(f"Texte vide : {child['chunk_id']}")

        if child["chunk_id"] in child_ids:
            raise ValueError(
                f"Sous-chunk duplique : {child['chunk_id']}"
            )

        child_ids.add(child["chunk_id"])
        parent_id = child["parent_chunk_id"]
        referenced_parents.add(parent_id)

        if parent_id not in parent_map:
            raise ValueError(f"Parent introuvable : {parent_id}")

        parent = parent_map[parent_id]

        if parent.get("doc_id") != child["doc_id"]:
            raise ValueError(
                f"doc_id incoherent : {child['chunk_id']}"
            )

        if parent.get("source") != child["source"]:
            raise ValueError(
                f"source incoherente : {child['chunk_id']}"
            )

    print(f"Sous-chunks : {len(children)}")
    print(f"Chunks parents : {len(parents)}")
    print(f"Parents references : {len(referenced_parents)}")
    print("Parents manquants : 0")
    print("Identifiants enfants dupliques : 0")
    print("RESULTAT : PASS")

    return parent_map


# ============================================================
# 4. PREPARATION DU PAYLOAD
# ============================================================

def build_payload(record):
    # Le champ page est obligatoire dans le gabarit.
    # Pour les donnees multi-pages, on utilise la page de debut.
    page = record.get("page")

    if page is None:
        page = record.get("page_start")

    payload = {
        "doc_id": record["doc_id"],
        "source": record["source"],
        "page": page,
        "category": record.get("category"),
        "content": record["text"],

        # Metadonnees supplementaires TunCase AI
        "chunk_id": record["chunk_id"],
        "parent_chunk_id": record["parent_chunk_id"],
        "chunk_index": record.get("chunk_index"),
        "ground_type": record.get("ground_type"),
        "boundary_id": record.get("boundary_id"),
        "page_start": record.get("page_start"),
        "page_end": record.get("page_end"),
        "start_offset": record.get("start_offset"),
        "end_offset": record.get("end_offset"),
        "char_count": record.get("char_count"),
        "evaluation_role": record.get("evaluation_role"),
        "segmentation_status": record.get("segmentation_status"),
        "subchunk_index": record.get("subchunk_index"),
        "subchunk_count": record.get("subchunk_count"),
        "is_subdivided": record.get("is_subdivided"),
        "subdivision_method": record.get("subdivision_method"),
        "subdivision_quality": record.get("subdivision_quality"),
        "embedding_model": MODEL_NAME,
        "vector_type": "dense"
    }

    return payload


# ============================================================
# 5. CONNEXION ET CREATION DE LA COLLECTION QDRANT
# ============================================================

def setup_qdrant():
    print("\nCONNEXION A QDRANT")
    print("=" * 65)
    print(f"URL : {QDRANT_URL}")
    print(f"Collection : {COLLECTION_NAME}")

    if DISTANCE_NAME.lower() != "cosine":
        raise ValueError(
            "Cette version attend QDRANT_DISTANCE=Cosine."
        )

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
        timeout=30
    )

    try:
        client.get_collections()
    except Exception as exc:
        raise RuntimeError(
            f"Qdrant inaccessible sur {QDRANT_URL}: {exc}"
        ) from exc

    if client.collection_exists(COLLECTION_NAME):
        info = client.get_collection(COLLECTION_NAME)
        vectors = info.config.params.vectors

        if isinstance(vectors, dict):
            raise ValueError(
                "La collection utilise des vecteurs nommes."
            )

        if vectors.size != VECTOR_SIZE:
            raise ValueError(
                f"Dimension existante incorrecte : {vectors.size}"
            )

        if vectors.distance != models.Distance.COSINE:
            raise ValueError(
                "La distance existante n'est pas Cosine."
            )

        print("Collection existante : configuration compatible.")

    else:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE
            )
        )

        print("Collection creee avec succes.")

    return client


# ============================================================
# 6. CHARGEMENT DU MODELE BGE-M3
# ============================================================

def load_embedding_model():
    print("\nCHARGEMENT DU MODELE BGE-M3")
    print("=" * 65)

    if DEVICE_SETTING not in ("auto", "cuda", "cpu"):
        raise ValueError("BGE_DEVICE doit etre auto, cuda ou cpu.")

    if DEVICE_SETTING == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA demande mais indisponible.")
        device = "cuda:0"

    elif DEVICE_SETTING == "cpu":
        device = "cpu"

    else:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    use_fp16 = device.startswith("cuda")

    print(f"Modele : {MODEL_NAME}")
    print(f"Device : {device}")
    print(f"FP16 : {use_fp16}")
    print(f"Dimension attendue : {VECTOR_SIZE}")
    print(f"Longueur maximale : {MAX_LENGTH}")
    print(f"Batch embedding : {ENCODE_BATCH_SIZE}")

    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=use_fp16,
        devices=device
    )

    return model


# ============================================================
# 7. GENERATION ET INDEXATION DES EMBEDDINGS
# ============================================================

def stable_point_id(chunk_id):
    return str(
        uuid.uuid5(
            uuid.NAMESPACE_URL,
            f"tuncase-ai:{chunk_id}"
        )
    )


def ingest(client, model, children):
    print("\nGENERATION DES EMBEDDINGS")
    print("=" * 65)

    points = []
    total = len(children)

    for index, record in enumerate(children, start=1):

        output = model.encode(
            [record["text"]],
            batch_size=ENCODE_BATCH_SIZE,
            max_length=MAX_LENGTH,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False
        )

        vector = np.asarray(
            output["dense_vecs"][0],
            dtype=np.float32
        )

        if vector.shape != (VECTOR_SIZE,):
            raise ValueError(
                f"Dimension incorrecte : {record['chunk_id']} "
                f"({vector.shape})"
            )

        if not np.isfinite(vector).all():
            raise ValueError(
                f"Embedding non fini : {record['chunk_id']}"
            )

        points.append(
            models.PointStruct(
                id=stable_point_id(record["chunk_id"]),
                vector=vector.tolist(),
                payload=build_payload(record)
            )
        )

        if len(points) >= UPSERT_BATCH_SIZE or index == total:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points,
                wait=True
            )

            print(
                f"Indexation Qdrant : "
                f"{min(index, total)}/{total}"
            )

            points.clear()

        if index % 10 == 0 or index == total:
            print(f"Embeddings generes : {index}/{total}")

    print("\nINDEXATION TERMINEE")


# ============================================================
# 8. VERIFICATION FINALE
# ============================================================

def verify_collection(client, expected):
    result = client.count(
        collection_name=COLLECTION_NAME,
        exact=True
    )

    print("\nVERIFICATION FINALE")
    print("=" * 65)
    print(f"Sous-chunks attendus : {expected}")
    print(f"Points dans Qdrant : {result.count}")

    if result.count != expected:
        raise RuntimeError(
            f"Nombre de points incorrect : "
            f"{result.count} au lieu de {expected}."
        )

    print("RESULTAT : PASS")


# ============================================================
# 9. EXECUTION PRINCIPALE
# ============================================================

def main():
    print("=" * 65)
    print("TUNCASE AI - PIPELINE D'INGESTION")
    print("=" * 65)

    print(f"Fichier .env : {ENV_PATH}")
    print(f"Modele : {MODEL_NAME}")
    print(f"Collection : {COLLECTION_NAME}")

    children = load_jsonl(SUBCHUNKS_PATH)
    parents = load_jsonl(PARENTS_PATH)

    if not children:
        raise ValueError("Aucun sous-chunk disponible.")

    validate_data(children, parents)

    client = setup_qdrant()
    model = load_embedding_model()

    ingest(client, model, children)
    verify_collection(client, len(children))

    print("\nINGESTION TERMINEE AVEC SUCCES.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERREUR : {exc}", file=sys.stderr)
        sys.exit(1)
