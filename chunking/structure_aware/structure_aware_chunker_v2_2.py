# -*- coding: utf-8 -*-

"""
STRUCTURE-AWARE CHUNKER V2.2
TunCase AI - Tunisian Court of Cassation

Objectif :
    Construire des chunks juridiques à partir des frontières
    Ground Truth V2 confirmées.

Entrées :
    reports/reconstructed_documents_v2.jsonl
    reports/ground_boundaries_primary_v2.csv

Sorties :
    reports/structure_aware_chunks_v2_2.jsonl
    reports/structure_aware_chunk_summary_v2_2.csv
    reports/structure_aware_chunk_quality_v2_2.csv

Important :
    - Utilise uniquement les 125 frontières principales.
    - N'utilise pas les 12 frontières réservées.
    - Ne réalise aucune subdivision adaptative.
    - Ne modifie aucun fichier source.
    - Vérifie la reconstruction intégrale des documents.
"""

import csv
import json
import hashlib
import re

from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

REPORTS_DIR = (
    ROOT_DIR
    / "chunking"
    / "structure_aware"
    / "reports"
)

INPUT_DOCUMENTS = (
    REPORTS_DIR
    / "reconstructed_documents_v2.jsonl"
)

INPUT_BOUNDARIES = (
    REPORTS_DIR
    / "ground_boundaries_primary_v2.csv"
)

OUTPUT_CHUNKS = (
    REPORTS_DIR
    / "structure_aware_chunks_v2_2.jsonl"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR
    / "structure_aware_chunk_summary_v2_2.csv"
)

OUTPUT_QUALITY = (
    REPORTS_DIR
    / "structure_aware_chunk_quality_v2_2.csv"
)


EXPECTED_DOCUMENTS = 120
EXPECTED_BOUNDARIES = 125

SEPARATOR = "\n"

ALLOWED_LABELS = {
    "individual_ground",
    "grouped_ground",
}


# ============================================================
# 2. UTILITAIRES
# ============================================================

def fail(message):
    raise ValueError(f"\n[ERREUR] {message}")


def load_jsonl(path):

    if not path.exists():
        fail(f"Fichier introuvable : {path}")

    records = []

    with path.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:
                fail(
                    f"JSON invalide ligne {line_number} "
                    f"dans {path.name} : {exc}"
                )

    return records


def load_csv(path):

    if not path.exists():
        fail(f"Fichier introuvable : {path}")

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def write_jsonl(path, records):

    with path.open("w", encoding="utf-8") as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )


def write_csv(path, records):

    if not records:
        fail(f"Aucune donnée à écrire dans {path.name}")

    fieldnames = list(records[0].keys())

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)


def make_doc_id(source):

    filename = Path(source).name
    stem = Path(filename).stem

    digest = hashlib.sha1(
        filename.encode("utf-8")
    ).hexdigest()[:8]

    return f"DOC_{stem}_{digest}"


def make_chunk_id(source, index):

    doc_id = make_doc_id(source)

    return f"{doc_id}_CH{index:04d}"


# ============================================================
# 3. CHARGEMENT DES DOCUMENTS RECONSTRUITS
# ============================================================

def load_documents():

    documents = load_jsonl(INPUT_DOCUMENTS)

    print("\n========== DOCUMENTS RECONSTRUITS ==========")

    if len(documents) != EXPECTED_DOCUMENTS:

        fail(
            f"Nombre de documents inattendu : "
            f"{len(documents)} au lieu de {EXPECTED_DOCUMENTS}"
        )

    documents_by_source = {}

    for doc in documents:

        source = doc.get("source")
        text = doc.get("text")
        page_spans = doc.get("page_spans")

        if not source:
            fail("Document sans source.")

        if not isinstance(text, str) or not text:
            fail(f"Texte absent ou invalide : {source}")

        if not isinstance(page_spans, list) or not page_spans:
            fail(f"Page spans absents : {source}")

        if source in documents_by_source:
            fail(f"Source dupliquée : {source}")

        # Vérification des informations générales.
        if len(text) != int(doc.get("char_count", -1)):

            fail(
                f"char_count incorrect pour {source}"
            )

        # Vérification des pages.
        previous_end = 0
        previous_page = None

        for span in page_spans:

            required = {
                "page",
                "start_offset",
                "end_offset",
            }

            if not required.issubset(span):
                fail(
                    f"Structure page_span invalide : {source}"
                )

            page = int(span["page"])
            start = int(span["start_offset"])
            end = int(span["end_offset"])

            if start < 0 or end < start or end > len(text):
                fail(
                    f"Offsets de page invalides : {source}, page {page}"
                )

            if start < previous_end:
                fail(
                    f"Chevauchement des page_spans : "
                    f"{source}, page {page}"
                )

            if previous_page is not None and page <= previous_page:
                fail(
                    f"Ordre des pages incorrect : {source}"
                )

            previous_end = end
            previous_page = page

        documents_by_source[source] = doc

    print(f"Documents chargés : {len(documents_by_source)}")

    return documents_by_source


# ============================================================
# 4. CHARGEMENT ET VALIDATION DES FRONTIÈRES
# ============================================================

def load_boundaries(documents_by_source):

    boundaries = load_csv(INPUT_BOUNDARIES)

    print("\n========== FRONTIÈRES PRINCIPALES ==========")

    if len(boundaries) != EXPECTED_BOUNDARIES:

        fail(
            f"Nombre de frontières incorrect : "
            f"{len(boundaries)} au lieu de {EXPECTED_BOUNDARIES}"
        )

    required_columns = {
        "boundary_id",
        "source",
        "page",
        "local_start_offset",
        "local_end_offset",
        "global_start_offset",
        "global_end_offset",
        "matched_text",
        "final_label",
        "semantic_review",
        "evaluation_role",
        "boundary_action",
        "position_status",
    }

    if not boundaries:
        fail("Aucune frontière trouvée.")

    missing_columns = (
        required_columns - set(boundaries[0].keys())
    )

    if missing_columns:
        fail(
            f"Colonnes manquantes dans le CSV : "
            f"{sorted(missing_columns)}"
        )

    seen_ids = set()

    boundaries_by_source = defaultdict(list)

    for boundary in boundaries:

        boundary_id = boundary["boundary_id"]
        source = boundary["source"]

        if not boundary_id or boundary_id in seen_ids:
            fail(f"Identifiant de frontière absent ou dupliqué : {boundary_id}")

        seen_ids.add(boundary_id)

        if source not in documents_by_source:
            fail(
                f"Source de frontière absente des documents : {source}"
            )

        if boundary["final_label"] not in ALLOWED_LABELS:
            fail(
                f"Label non autorisé pour {boundary_id} : "
                f"{boundary['final_label']}"
            )

        if boundary["semantic_review"] != "confirmed":
            fail(
                f"Frontière non confirmée : {boundary_id}"
            )

        if boundary["evaluation_role"] != "primary":
            fail(
                f"Frontière hors ensemble principal : {boundary_id}"
            )

        if boundary["boundary_action"] != "create_boundary":
            fail(
                f"Action incorrecte : {boundary_id}"
            )

        if boundary["position_status"] != "exact_match":
            fail(
                f"Position non exacte : {boundary_id}"
            )

        try:
            page = int(boundary["page"])

            local_start = int(
                boundary["local_start_offset"]
            )

            local_end = int(
                boundary["local_end_offset"]
            )

            global_start = int(
                boundary["global_start_offset"]
            )

            global_end = int(
                boundary["global_end_offset"]
            )

        except (TypeError, ValueError):
            fail(
                f"Offsets non numériques : {boundary_id}"
            )

        if local_start < 0 or local_end <= local_start:
            fail(
                f"Offsets locaux invalides : {boundary_id}"
            )

        if global_start < 0 or global_end <= global_start:
            fail(
                f"Offsets globaux invalides : {boundary_id}"
            )

        doc = documents_by_source[source]
        text = doc["text"]

        if global_end > len(text):
            fail(
                f"Frontière hors document : {boundary_id}"
            )

        # Vérification du page_span correspondant.
        page_spans = doc["page_spans"]

        matching_spans = [
            span
            for span in page_spans
            if int(span["page"]) == page
        ]

        if len(matching_spans) != 1:
            fail(
                f"Page introuvable ou ambiguë pour {boundary_id}"
            )

        span = matching_spans[0]

        expected_global_start = (
            int(span["start_offset"]) + local_start
        )

        expected_global_end = (
            int(span["start_offset"]) + local_end
        )

        if global_start != expected_global_start:
            fail(
                f"Global start incohérent : {boundary_id}"
            )

        if global_end != expected_global_end:
            fail(
                f"Global end incohérent : {boundary_id}"
            )

        # Vérification exacte du texte de la frontière.
        actual_text = text[global_start:global_end]

        if actual_text != boundary["matched_text"]:
            fail(
                f"Texte de frontière différent du texte source : "
                f"{boundary_id}"
            )

        boundaries_by_source[source].append({

            "boundary_id": boundary_id,

            "page": page,

            "local_start_offset": local_start,
            "local_end_offset": local_end,

            "global_start_offset": global_start,
            "global_end_offset": global_end,

            "matched_text": boundary["matched_text"],

            "final_label": boundary["final_label"],

            "semantic_review": boundary["semantic_review"],

            "evaluation_role": boundary["evaluation_role"],

        })

    # Vérification des positions et chevauchements.
    for source, items in boundaries_by_source.items():

        items.sort(
            key=lambda x: (
                x["global_start_offset"],
                x["global_end_offset"]
            )
        )

        previous = None

        for current in items:

            if previous is not None:

                if (
                    current["global_start_offset"]
                    < previous["global_end_offset"]
                ):

                    fail(
                        f"Frontières chevauchantes : "
                        f"{previous['boundary_id']} / "
                        f"{current['boundary_id']}"
                    )

                if (
                    current["global_start_offset"]
                    == previous["global_start_offset"]
                ):

                    fail(
                        f"Deux frontières ont le même début : "
                        f"{current['boundary_id']}"
                    )

            previous = current

    print(f"Frontières chargées : {len(seen_ids)}")

    print(
        "Répartition :",
        dict(
            Counter(
                b["final_label"]
                for items in boundaries_by_source.values()
                for b in items
            )
        )
    )

    return boundaries_by_source


# ============================================================
# 5. DÉTERMINATION DES PAGES D'UN CHUNK
# ============================================================

def get_chunk_pages(start, end, page_spans):

    overlapping = [

        int(span["page"])

        for span in page_spans

        if (
            start < int(span["end_offset"])
            and end > int(span["start_offset"])
        )
    ]

    if not overlapping:

        nearest = min(
            page_spans,
            key=lambda span: abs(
                int(span["start_offset"]) - start
            )
        )

        page = int(nearest["page"])

        return page, page

    return min(overlapping), max(overlapping)


# ============================================================
# 6. CONSTRUCTION DES CHUNKS JURIDIQUES
# ============================================================

def build_document_chunks(doc, boundaries):

    source = doc["source"]
    text = doc["text"]
    page_spans = doc["page_spans"]

    doc_id = make_doc_id(source)

    chunks = []

    # Cas 1 : aucune frontière dans le document.
    if not boundaries:

        page_start, page_end = get_chunk_pages(
            0,
            len(text),
            page_spans
        )

        chunks.append({

            "doc_id": doc_id,
            "source": source,

            "chunk_index": 1,
            "chunk_id": make_chunk_id(source, 1),

            "parent_chunk_id": None,

            "category": "unsegmented_document",
            "ground_type": None,
            "boundary_id": None,

            "page": page_start,
            "page_start": page_start,
            "page_end": page_end,

            "start_offset": 0,
            "end_offset": len(text),

            "char_count": len(text),

            "evaluation_role": "primary",

            "segmentation_status": "no_boundary",

            "text": text,

        })

        return chunks

    # Cas 2 : contexte avant la première frontière.
    first_start = boundaries[0]["global_start_offset"]

    if first_start > 0:

        page_start, page_end = get_chunk_pages(
            0,
            first_start,
            page_spans
        )

        chunks.append({

            "doc_id": doc_id,
            "source": source,

            "chunk_index": 1,
            "chunk_id": make_chunk_id(source, 1),

            "parent_chunk_id": None,

            "category": "initial_context",
            "ground_type": None,
            "boundary_id": None,

            "page": page_start,
            "page_start": page_start,
            "page_end": page_end,

            "start_offset": 0,
            "end_offset": first_start,

            "char_count": first_start,

            "evaluation_role": "primary",

            "segmentation_status": "initial_context",

            "text": text[:first_start],

        })

    # Cas 3 : construction des chunks à partir des frontières.
    for index, boundary in enumerate(boundaries):

        start = boundary["global_start_offset"]

        if index + 1 < len(boundaries):

            end = boundaries[index + 1]["global_start_offset"]

        else:

            end = len(text)

        if end <= start:
            fail(
                f"Intervalle de chunk invalide : "
                f"{boundary['boundary_id']}"
            )

        chunk_text = text[start:end]

        if not chunk_text:
            fail(
                f"Chunk vide : {boundary['boundary_id']}"
            )

        page_start, page_end = get_chunk_pages(
            start,
            end,
            page_spans
        )

        chunk_index = len(chunks) + 1

        chunks.append({

            "doc_id": doc_id,
            "source": source,

            "chunk_index": chunk_index,
            "chunk_id": make_chunk_id(
                source,
                chunk_index
            ),

            "parent_chunk_id": None,

            "category": boundary["final_label"],
            "ground_type": boundary["final_label"],

            "boundary_id": boundary["boundary_id"],

            "page": page_start,
            "page_start": page_start,
            "page_end": page_end,

            "start_offset": start,
            "end_offset": end,

            "char_count": len(chunk_text),

            "evaluation_role": "primary",

            "segmentation_status": "ground_boundary",

            "text": chunk_text,

        })

    return chunks


# ============================================================
# 7. VALIDATION DE LA RECONSTRUCTION INTÉGRALE
# ============================================================

def validate_document_chunks(doc, chunks):

    source = doc["source"]
    original_text = doc["text"]

    if not chunks:
        fail(f"Aucun chunk généré : {source}")

    ordered = sorted(
        chunks,
        key=lambda chunk: chunk["start_offset"]
    )

    reconstructed = []
    expected_start = 0

    for chunk in ordered:

        start = int(chunk["start_offset"])
        end = int(chunk["end_offset"])

        if start != expected_start:

            fail(
                f"Discontinuité des offsets dans {source} : "
                f"attendu {expected_start}, obtenu {start}"
            )

        if end < start:
            fail(
                f"Intervalle négatif dans {source}"
            )

        expected_text = original_text[start:end]

        if chunk["text"] != expected_text:

            fail(
                f"Texte de chunk différent de la source : "
                f"{chunk['chunk_id']}"
            )

        if len(chunk["text"]) != chunk["char_count"]:

            fail(
                f"char_count incorrect : {chunk['chunk_id']}"
            )

        # Métadonnées obligatoires.
        required = [
            "doc_id",
            "source",
            "page",
            "category",
            "text",
        ]

        for field in required:

            if field not in chunk or chunk[field] is None:
                fail(
                    f"Métadonnée absente : "
                    f"{field} dans {chunk['chunk_id']}"
                )

        reconstructed.append(chunk["text"])

        expected_start = end

    if expected_start != len(original_text):

        fail(
            f"Couverture incomplète dans {source} : "
            f"{expected_start}/{len(original_text)}"
        )

    reconstructed_text = "".join(reconstructed)

    if reconstructed_text != original_text:

        fail(
            f"Reconstruction intégrale incorrecte : {source}"
        )

    return True


# ============================================================
# 8. VALIDATION GLOBALE ET RAPPORTS
# ============================================================

def validate_global_results(
    documents_by_source,
    chunks_by_source
):

    print("\n========== VALIDATION GLOBALE ==========")

    if len(chunks_by_source) != len(documents_by_source):

        fail(
            "Tous les documents ne possèdent pas de chunks."
        )

    all_chunks = [

        chunk

        for chunks in chunks_by_source.values()

        for chunk in chunks

    ]

    chunk_ids = [
        chunk["chunk_id"]
        for chunk in all_chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        fail("Identifiants de chunks dupliqués.")

    verified_documents = 0

    for source, doc in documents_by_source.items():

        chunks = chunks_by_source[source]

        validate_document_chunks(doc, chunks)

        verified_documents += 1

    print(
        f"Documents reconstruits et validés : "
        f"{verified_documents}"
    )

    print(
        f"Nombre total de chunks : {len(all_chunks)}"
    )

    print(
        "Identifiants de chunks uniques : OK"
    )

    return all_chunks


def generate_reports(
    documents_by_source,
    chunks_by_source
):

    summary_records = []
    quality_records = []

    for source, doc in documents_by_source.items():

        chunks = chunks_by_source[source]

        categories = Counter(
            chunk["category"]
            for chunk in chunks
        )

        summary_records.append({

            "source": source,

            "doc_id": make_doc_id(source),

            "page_count": doc["page_count"],

            "document_char_count": len(doc["text"]),

            "chunk_count": len(chunks),

            "individual_ground_count": categories.get(
                "individual_ground", 0
            ),

            "grouped_ground_count": categories.get(
                "grouped_ground", 0
            ),

            "initial_context_count": categories.get(
                "initial_context", 0
            ),

            "unsegmented_document_count": categories.get(
                "unsegmented_document", 0
            ),

            "total_chunk_chars": sum(
                chunk["char_count"]
                for chunk in chunks
            ),

            "reconstruction_status": "passed",

        })

        for chunk in chunks:

            quality_records.append({

                "chunk_id": chunk["chunk_id"],

                "doc_id": chunk["doc_id"],

                "source": source,

                "category": chunk["category"],

                "boundary_id": chunk["boundary_id"],

                "page_start": chunk["page_start"],

                "page_end": chunk["page_end"],

                "start_offset": chunk["start_offset"],

                "end_offset": chunk["end_offset"],

                "char_count": chunk["char_count"],

                "has_text": bool(chunk["text"]),

                "offsets_valid": True,

                "metadata_valid": True,

                "reconstruction_valid": True,

            })

    write_csv(OUTPUT_SUMMARY, summary_records)

    write_csv(OUTPUT_QUALITY, quality_records)

    print("\n========== RAPPORTS GÉNÉRÉS ==========")

    print(f"Résumé : {OUTPUT_SUMMARY}")

    print(f"Qualité : {OUTPUT_QUALITY}")


# ============================================================
# 9. MAIN
# ============================================================

def main():

    print("=" * 75)
    print("STRUCTURE-AWARE CHUNKER V2.2")
    print("=" * 75)

    print("\nRépertoire du projet :", ROOT_DIR)

    print("\nChargement des entrées...")

    # 1. Documents.
    documents_by_source = load_documents()

    # 2. Frontières principales.
    boundaries_by_source = load_boundaries(
        documents_by_source
    )

    total_boundaries = sum(
        len(items)
        for items in boundaries_by_source.values()
    )

    if total_boundaries != EXPECTED_BOUNDARIES:

        fail("Le nombre total de frontières est incorrect.")

    # 3. Construction des chunks.
    print("\n========== CONSTRUCTION DES CHUNKS ==========")

    chunks_by_source = {}

    for source, doc in documents_by_source.items():

        boundaries = boundaries_by_source.get(
            source,
            []
        )

        chunks = build_document_chunks(
            doc,
            boundaries
        )

        chunks_by_source[source] = chunks

    # 4. Validation intégrale.
    all_chunks = validate_global_results(
        documents_by_source,
        chunks_by_source
    )

    # 5. Contrôle des frontières utilisées.
    used_boundary_ids = {

        chunk["boundary_id"]

        for chunk in all_chunks

        if chunk["boundary_id"] is not None

    }

    expected_boundary_ids = {

        boundary["boundary_id"]

        for items in boundaries_by_source.values()

        for boundary in items

    }

    if used_boundary_ids != expected_boundary_ids:

        fail(
            "Les frontières utilisées ne correspondent pas "
            "exactement aux 125 frontières principales."
        )

    # 6. Vérification des métadonnées et des identifiants.
    all_chunk_ids = [
        chunk["chunk_id"]
        for chunk in all_chunks
    ]

    if len(all_chunk_ids) != len(set(all_chunk_ids)):
        fail("Identifiants de chunks dupliqués.")

    # 7. Sauvegarde des résultats.
    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    write_jsonl(
        OUTPUT_CHUNKS,
        all_chunks
    )

    # 8. Rapports.
    generate_reports(
        documents_by_source,
        chunks_by_source
    )

    # 9. Statistiques finales.
    category_counts = Counter(
        chunk["category"]
        for chunk in all_chunks
    )

    lengths = [
        chunk["char_count"]
        for chunk in all_chunks
    ]

    print("\n" + "=" * 75)
    print("RÉSULTAT FINAL V2.2")
    print("=" * 75)

    print(f"Documents traités : {len(documents_by_source)}")

    print(f"Frontières utilisées : {len(used_boundary_ids)}")

    print(f"Chunks générés : {len(all_chunks)}")

    print("\nRépartition des chunks :")

    for category, count in sorted(category_counts.items()):

        print(f"  {category:<25} : {count}")

    print("\nStatistiques des tailles :")

    print(f"  Minimum : {min(lengths)} caractères")

    print(f"  Maximum : {max(lengths)} caractères")

    print(
        f"  Moyenne : {sum(lengths) / len(lengths):.2f} caractères"
    )

    print("\nVérifications :")

    print("  [OK] 120 documents traités")

    print("  [OK] 125 frontières principales utilisées")

    print("  [OK] Positions exactes vérifiées")

    print("  [OK] Pages et offsets cohérents")

    print("  [OK] Identifiants uniques")

    print("  [OK] Reconstruction intégrale des documents")

    print("  [OK] Aucun texte perdu")

    print("\nFICHIER PRINCIPAL :")

    print(OUTPUT_CHUNKS)

    print("\n" + "=" * 75)
    print("CHUNKER V2.2 TERMINÉ AVEC SUCCÈS")
    print("=" * 75)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:

        print("\n" + "=" * 75)
        print("ÉCHEC DU CHUNKER V2.2")
        print("=" * 75)

        print(str(exc))

        raise