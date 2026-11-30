
import os
import csv
import json
import math
import argparse
import logging

from pathlib import Path
from collections import defaultdict

from FlagEmbedding import BGEM3FlagModel
from qdrant_client import QdrantClient


# ============================================================
# CONFIGURATION
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger("RetrievalEvaluation")

# Chemin racine du projet :
# evaluate_retrieval.py -> evaluation -> structure_aware
# -> chunking -> racine du projet
ROOT = Path(__file__).resolve().parents[3]

DATASET_DIR = ROOT / "chunking" / "structure_aware" / "evaluation" / "datasets"
REPORT_DIR = ROOT / "chunking" / "structure_aware" / "evaluation" / "reports"


# ============================================================
# ENVIRONMENT
# ============================================================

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


MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "BAAI/bge-m3"
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "tuncase_cases_bge_m3"
)

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")

QDRANT_PORT = int(
    os.getenv("QDRANT_REST_PORT", "6333")
)

QDRANT_URL = os.getenv("QDRANT_URL")

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

MAX_LENGTH = int(
    os.getenv("BGE_MAX_LENGTH", "4096")
)

DEVICE_SETTING = os.getenv(
    "BGE_DEVICE",
    "auto"
)


# ============================================================
# CSV UTILITIES
# ============================================================

def read_csv(path):

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def write_csv(path, rows, fields):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# LOAD QUERIES AND QRELS
# ============================================================

def load_qrels(path, query_ids):

    rows = read_csv(path)

    qrels = defaultdict(dict)

    for row in rows:

        qid = row["query_id"]
        cid = row["chunk_id"]

        relevance = int(row["relevance"])

        if qid not in query_ids:

            raise ValueError(
                f"Query inconnue dans Qrels : {qid}"
            )

        if cid in qrels[qid]:

            raise ValueError(
                f"Annotation dupliquee : {qid} / {cid}"
            )

        if relevance not in (1, 2, 3):

            raise ValueError(
                f"Niveau de pertinence invalide : {row}"
            )

        qrels[qid][cid] = relevance

    return qrels


# ============================================================
# DEVICE
# ============================================================

def get_device():

    if DEVICE_SETTING.lower() in ("cuda", "cpu"):

        return DEVICE_SETTING.lower()

    import torch

    return (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


# ============================================================
# QDRANT CONNECTION
# ============================================================

def create_qdrant_client():

    if QDRANT_URL:

        return QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY
        )

    return QdrantClient(
        host=QDRANT_HOST,
        port=QDRANT_PORT,
        api_key=QDRANT_API_KEY
    )


# ============================================================
# RETRIEVAL
# ============================================================

def retrieve_all(queries, top_k):

    device = get_device()

    logger.info("Chargement du modele : %s", MODEL_NAME)
    logger.info("Device : %s", device)
    logger.info("Collection : %s", COLLECTION_NAME)

    model = BGEM3FlagModel(
        MODEL_NAME,
        use_fp16=(device == "cuda"),
        device=device
    )

    client = create_qdrant_client()

    retrieved = {}

    try:

        collection_info = client.get_collection(
            collection_name=COLLECTION_NAME
        )

        logger.info(
            "Collection accessible. Points : %s",
            collection_info.points_count
        )

        for index, query in enumerate(queries, 1):

            qid = query["query_id"]
            question = query["question"]

            logger.info(
                "[%d/%d] Recherche : %s",
                index,
                len(queries),
                qid
            )

            encoded = model.encode(
                [question],
                batch_size=1,
                max_length=MAX_LENGTH
            )

            vector = encoded["dense_vecs"][0].tolist()

            response = client.query_points(
                collection_name=COLLECTION_NAME,
                query=vector,
                limit=top_k,
                with_payload=True
            )

            results = []

            for point in response.points:

                payload = point.payload or {}

                chunk_id = payload.get("chunk_id")

                if not chunk_id:

                    raise ValueError(
                        f"chunk_id absent du payload Qdrant : {qid}"
                    )

                results.append({

                    "chunk_id": chunk_id,

                    "score": float(point.score),

                    "source": payload.get("source", ""),

                    "category": payload.get("category", ""),

                    "page_start": payload.get(
                        "page_start",
                        payload.get("page", "")
                    ),

                    "page_end": payload.get(
                        "page_end",
                        payload.get("page", "")
                    )
                })

            retrieved[qid] = results

    finally:

        client.close()

    return retrieved


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    results,
    qrels,
    k,
    threshold
):

    ranked_ids = [
        result["chunk_id"]
        for result in results[:k]
    ]

    # Pertinence binaire pour Precision, Recall et MRR.
    relevant_ids = {

        cid
        for cid, relevance in qrels.items()
        if relevance >= threshold

    }

    relevant_found = sum(

        1
        for cid in ranked_ids
        if cid in relevant_ids

    )

    precision = (

        relevant_found / k
        if k else 0.0

    )

    recall = (

        relevant_found / len(relevant_ids)
        if relevant_ids else 0.0

    )

    # MRR
    reciprocal_rank = 0.0

    for rank, cid in enumerate(ranked_ids, 1):

        if cid in relevant_ids:

            reciprocal_rank = 1.0 / rank
            break

    # nDCG : pertinence graduee 1, 2, 3.
    gains = [

        qrels.get(cid, 0)
        for cid in ranked_ids

    ]

    dcg = sum(

        (2 ** gain - 1) / math.log2(rank + 1)

        for rank, gain in enumerate(gains, 1)

    )

    ideal_gains = sorted(
        qrels.values(),
        reverse=True
    )[:k]

    idcg = sum(

        (2 ** gain - 1) / math.log2(rank + 1)

        for rank, gain in enumerate(ideal_gains, 1)

    )

    ndcg = (

        dcg / idcg
        if idcg else 0.0

    )

    return {

        f"precision@{k}": precision,

        f"recall@{k}": recall,

        f"mrr@{k}": reciprocal_rank,

        f"ndcg@{k}": ndcg,

        "relevant_total": len(relevant_ids),

        "relevant_found": relevant_found

    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Evaluation Retrieval BGE-M3 + Qdrant"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10
    )

    parser.add_argument(
        "--threshold",
        type=int,
        default=2
    )

    args = parser.parse_args()

    if args.top_k < 10:

        parser.error(
            "--top-k doit etre au moins egal a 10"
        )

    if args.threshold not in (1, 2, 3):

        parser.error(
            "--threshold doit etre 1, 2 ou 3"
        )

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Files
    # --------------------------------------------------------

    queries_path = (
        DATASET_DIR / "retrieval_queries_v1.csv"
    )

    qrels_v1_path = (
        DATASET_DIR / "retrieval_qrels_v1.csv"
    )

    qrels_v2_path = (
        DATASET_DIR / "retrieval_qrels_v2.csv"
    )

    for path in (
        queries_path,
        qrels_v1_path,
        qrels_v2_path
    ):

        if not path.exists():

            raise FileNotFoundError(
                f"Fichier introuvable : {path}"
            )

    # --------------------------------------------------------
    # Load queries
    # --------------------------------------------------------

    queries = read_csv(queries_path)

    if len(queries) != 30:

        raise ValueError(
            f"30 questions attendues, trouvees : {len(queries)}"
        )

    query_ids = {

        query["query_id"]
        for query in queries

    }

    if len(query_ids) != len(queries):

        raise ValueError(
            "Identifiants de questions dupliques."
        )

    # --------------------------------------------------------
    # Load Qrels
    # --------------------------------------------------------

    qrels_v1 = load_qrels(
        qrels_v1_path,
        query_ids
    )

    qrels_v2 = load_qrels(
        qrels_v2_path,
        query_ids
    )

    logger.info(
        "Questions : %d",
        len(queries)
    )

    logger.info(
        "Annotations V1 : %d",
        sum(len(x) for x in qrels_v1.values())
    )

    logger.info(
        "Annotations V2 : %d",
        sum(len(x) for x in qrels_v2.values())
    )

    # --------------------------------------------------------
    # One retrieval execution for both Qrels
    # --------------------------------------------------------

    retrieved = retrieve_all(
        queries,
        args.top_k
    )

    # --------------------------------------------------------
    # Save raw retrieval results
    # --------------------------------------------------------

    raw_path = (
        REPORT_DIR / "retrieval_results_top10.jsonl"
    )

    with raw_path.open(
        "w",
        encoding="utf-8"
    ) as f:

        for query in queries:

            qid = query["query_id"]

            record = {

                "query_id": qid,

                "question": query["question"],

                "language": query["language"],

                "query_type": query["query_type"],

                "results": retrieved[qid]

            }

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    # --------------------------------------------------------
    # Calculate metrics per query
    # --------------------------------------------------------

    metrics_v1 = []
    metrics_v2 = []

    for query in queries:

        qid = query["query_id"]

        results = retrieved[qid]

        common = {

            "query_id": qid,

            "language": query["language"],

            "query_type": query["query_type"]

        }

        m1 = calculate_metrics(

            results,

            qrels_v1.get(qid, {}),

            args.top_k,

            args.threshold

        )

        m2 = calculate_metrics(

            results,

            qrels_v2.get(qid, {}),

            args.top_k,

            args.threshold

        )

        metrics_v1.append({
            **common,
            **m1
        })

        metrics_v2.append({
            **common,
            **m2
        })

    # --------------------------------------------------------
    # Save V1 and V2 metrics
    # --------------------------------------------------------

    metric_fields = [

        "query_id",

        "language",

        "query_type",

        f"precision@{args.top_k}",

        f"recall@{args.top_k}",

        f"mrr@{args.top_k}",

        f"ndcg@{args.top_k}",

        "relevant_total",

        "relevant_found"

    ]

    v1_path = (
        REPORT_DIR / "retrieval_metrics_v1.csv"
    )

    v2_path = (
        REPORT_DIR / "retrieval_metrics_v2.csv"
    )

    write_csv(
        v1_path,
        metrics_v1,
        metric_fields
    )

    write_csv(
        v2_path,
        metrics_v2,
        metric_fields
    )

    # --------------------------------------------------------
    # Aggregate metrics
    # --------------------------------------------------------

    metric_names = [

        f"precision@{args.top_k}",

        f"recall@{args.top_k}",

        f"mrr@{args.top_k}",

        f"ndcg@{args.top_k}"

    ]

    comparison = []

    for metric in metric_names:

        avg_v1 = sum(

            row[metric]
            for row in metrics_v1

        ) / len(metrics_v1)

        avg_v2 = sum(

            row[metric]
            for row in metrics_v2

        ) / len(metrics_v2)

        comparison.append({

            "metric": metric,

            "qrels_v1": round(avg_v1, 6),

            "qrels_v2": round(avg_v2, 6),

            "difference_v2_minus_v1": round(
                avg_v2 - avg_v1,
                6
            )

        })

    # --------------------------------------------------------
    # Save comparison
    # --------------------------------------------------------

    comparison_path = (

        REPORT_DIR /
        "retrieval_comparison_v1_v2.csv"

    )

    write_csv(

        comparison_path,

        comparison,

        [

            "metric",

            "qrels_v1",

            "qrels_v2",

            "difference_v2_minus_v1"

        ]

    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("EVALUATION RETRIEVAL TERMINEE")

    print("=" * 75)

    print(
        f"Questions traitees : {len(queries)}"
    )

    print(
        f"Resultats par question : {args.top_k}"
    )

    print(
        f"Seuil de pertinence : >= {args.threshold}"
    )

    print("\nCOMPARAISON MOYENNE")

    print("-" * 75)

    for row in comparison:

        print(

            f"{row['metric']:15s} "

            f"V1={row['qrels_v1']:.4f} | "

            f"V2={row['qrels_v2']:.4f} | "

            f"Delta={row['difference_v2_minus_v1']:+.4f}"

        )

    print("\nFICHIERS GENERES")

    print(raw_path)

    print(v1_path)

    print(v2_path)

    print(comparison_path)

    print("\nRESULTAT : PASS")


if __name__ == "__main__":

    main()
