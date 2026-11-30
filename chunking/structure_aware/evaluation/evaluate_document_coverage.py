
# -*- coding: utf-8 -*-

"""
EVALUATION DE LA COUVERTURE DOCUMENTAIRE
STRUCTURE-AWARE CHUNKING V2.2

Objectifs :
1. Vérifier que chaque document reconstruit possède des chunks.
2. Vérifier les références documentaires par source.
3. Détecter les chunks orphelins.
4. Vérifier la reconstruction exacte du texte.
5. Vérifier la couverture et la continuité des offsets.
6. Vérifier la couverture des pages.
7. Vérifier la cohérence des sources.
8. Produire des rapports TXT et CSV.

IMPORTANT :
- Les documents reconstruits utilisent "source" comme identifiant.
- Les chunks utilisent "doc_id" et "source".
- La correspondance documentaire est réalisée par "source".
"""

import json
import csv
from pathlib import Path
from collections import Counter


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[3]

DOCUMENT_FILE = (
    PROJECT_DIR
    / "chunking"
    / "structure_aware"
    / "reports"
    / "reconstructed_documents_v2.jsonl"
)

CHUNK_FILE = (
    PROJECT_DIR
    / "chunking"
    / "structure_aware"
    / "reports"
    / "structure_aware_chunks_v2_2.jsonl"
)

REPORT_DIR = (
    PROJECT_DIR
    / "chunking"
    / "structure_aware"
    / "evaluation"
    / "reports"
)

REPORT_FILE = REPORT_DIR / "document_coverage_report_v1.txt"
DETAILS_FILE = REPORT_DIR / "document_coverage_details_v1.csv"
ISSUES_FILE = REPORT_DIR / "document_coverage_issues_v1.csv"


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def load_jsonl(path):
    """Charge un fichier JSONL."""

    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            try:
                records.append(json.loads(line))

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"JSON invalide dans {path}, ligne {line_number}: {exc}"
                )

    return records


def is_missing(value):
    """Vérifie si une valeur est absente."""

    return (
        value is None
        or value == ""
    )


def valid_integer(value):
    """Vérifie si une valeur est un entier valide."""

    return (
        isinstance(value, int)
        and not isinstance(value, bool)
    )


def add_issue(
    issues,
    doc_id,
    source,
    check,
    issue,
    expected="",
    actual=""
):
    """Ajoute une anomalie."""

    issues.append({
        "doc_id": str(doc_id) if doc_id is not None else "",
        "source": str(source) if source is not None else "",
        "check": check,
        "issue": issue,
        "expected": str(expected),
        "actual": str(actual)
    })


def write_csv(path, rows, fieldnames):
    """Écrit un fichier CSV en UTF-8 avec BOM."""

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


def percentage(numerator, denominator):
    """Calcule un pourcentage."""

    if denominator == 0:
        return 0.0

    return numerator / denominator * 100


# ============================================================
# 3. INITIALISATION
# ============================================================

print("=" * 78)
print("EVALUATION DE LA COUVERTURE DOCUMENTAIRE")
print("STRUCTURE-AWARE CHUNKING V2.2")
print("=" * 78)

if not DOCUMENT_FILE.exists():
    raise FileNotFoundError(
        f"Fichier des documents introuvable : {DOCUMENT_FILE}"
    )

if not CHUNK_FILE.exists():
    raise FileNotFoundError(
        f"Fichier des chunks introuvable : {CHUNK_FILE}"
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)

documents = load_jsonl(DOCUMENT_FILE)
chunks = load_jsonl(CHUNK_FILE)

print("\nDocuments reconstruits :", len(documents))
print("Chunks parents :", len(chunks))

if not documents or not chunks:
    raise ValueError("Un des fichiers JSONL est vide.")


# ============================================================
# 4. VALIDATION DES SCHEMAS
# ============================================================

document_fields = set(documents[0].keys())
chunk_fields = set(chunks[0].keys())

required_document_fields = {
    "source",
    "text",
    "page_spans"
}

required_chunk_fields = {
    "doc_id",
    "source",
    "chunk_id",
    "category",
    "text",
    "start_offset",
    "end_offset",
    "page_start",
    "page_end"
}

missing_document_fields = (
    required_document_fields - document_fields
)

missing_chunk_fields = (
    required_chunk_fields - chunk_fields
)

if missing_document_fields:
    raise ValueError(
        "Champs absents des documents reconstruits : "
        + str(sorted(missing_document_fields))
    )

if missing_chunk_fields:
    raise ValueError(
        "Champs absents des chunks : "
        + str(sorted(missing_chunk_fields))
    )


# ============================================================
# 5. INDEXATION DES DOCUMENTS PAR SOURCE
# ============================================================

issues = []
details = []

document_lookup = {}

for document in documents:

    source = document.get("source")

    if is_missing(source):
        add_issue(
            issues,
            "",
            "",
            "document_identifier",
            "missing_document_source"
        )
        continue

    source = str(source)

    if source in document_lookup:

        add_issue(
            issues,
            "",
            source,
            "document_identifier",
            "duplicate_document_source"
        )

    else:
        document_lookup[source] = document


# ============================================================
# 6. REGROUPEMENT DES CHUNKS PAR SOURCE
# ============================================================

chunks_by_document = {}

for chunk in chunks:

    source = chunk.get("source")

    if is_missing(source):

        add_issue(
            issues,
            chunk.get("doc_id", ""),
            "",
            "chunk_document_reference",
            "missing_source"
        )

        continue

    source = str(source)

    chunks_by_document.setdefault(
        source, []
    ).append(chunk)


# ============================================================
# 7. DETECTION DES CHUNKS ORPHELINS
# ============================================================

orphan_chunks = []

for source, group in chunks_by_document.items():

    if source not in document_lookup:

        orphan_chunks.extend(group)

        for chunk in group:

            add_issue(
                issues,
                chunk.get("doc_id", ""),
                source,
                "document_reference",
                "chunk_references_unknown_document"
            )


# ============================================================
# 8. COMPTEURS GENERAUX
# ============================================================

documents_with_chunks = 0
documents_without_chunks = 0

exact_reconstruction_count = 0
offset_coverage_count = 0
page_coverage_count = 0
source_consistency_count = 0

valid_document_count = 0

category_counter = Counter()

for chunk in chunks:
    category_counter[
        str(chunk.get("category", "unknown"))
    ] += 1


# ============================================================
# 9. ANALYSE DOCUMENT PAR DOCUMENT
# ============================================================

for source, document in document_lookup.items():

    document_text = document.get("text")

    if not isinstance(document_text, str):

        document_text = ""

        add_issue(
            issues,
            "",
            source,
            "document_text",
            "invalid_document_text"
        )

    document_length = len(document_text)

    group = chunks_by_document.get(source, [])

    # --------------------------------------------------------
    # 9.1 Identification des doc_id
    # --------------------------------------------------------

    doc_ids = sorted(set(
        str(chunk.get("doc_id"))
        for chunk in group
        if not is_missing(chunk.get("doc_id"))
    ))

    if len(doc_ids) > 1:

        add_issue(
            issues,
            ";".join(doc_ids),
            source,
            "document_identity",
            "multiple_doc_ids_for_same_source",
            "1 doc_id",
            len(doc_ids)
        )

    doc_id = doc_ids[0] if doc_ids else ""

    # --------------------------------------------------------
    # 9.2 Tri des chunks par offsets
    # --------------------------------------------------------

    group = sorted(
        group,
        key=lambda item: (
            item.get("start_offset")
            if valid_integer(item.get("start_offset"))
            else -1
        )
    )

    row = {
        "doc_id": ";".join(doc_ids),
        "source": source,
        "document_char_count": document_length,
        "document_page_count": document.get("page_count", ""),
        "chunk_count": len(group),
        "categories": "",
        "source_consistency": False,
        "exact_reconstruction": False,
        "offset_coverage": False,
        "page_coverage": False,
        "missing_pages": "",
        "extra_pages": "",
        "first_offset": "",
        "last_offset": "",
        "document_valid": False
    }

    if not group:

        documents_without_chunks += 1

        add_issue(
            issues,
            "",
            source,
            "chunk_coverage",
            "document_without_chunks"
        )

        details.append(row)
        continue

    documents_with_chunks += 1

    # --------------------------------------------------------
    # 9.3 Vérification des catégories
    # --------------------------------------------------------

    categories = sorted(set(
        str(chunk.get("category", "unknown"))
        for chunk in group
    ))

    row["categories"] = ";".join(categories)

    # --------------------------------------------------------
    # 9.4 Cohérence des sources
    # --------------------------------------------------------

    source_ok = True

    for chunk in group:

        chunk_source = chunk.get("source")

        if (
            is_missing(chunk_source)
            or str(chunk_source) != source
        ):

            source_ok = False

            add_issue(
                issues,
                chunk.get("doc_id", ""),
                source,
                "source_consistency",
                "document_chunk_source_mismatch",
                source,
                chunk_source
            )

    row["source_consistency"] = source_ok

    if source_ok:
        source_consistency_count += 1

    # --------------------------------------------------------
    # 9.5 Vérification des offsets
    # --------------------------------------------------------

    offset_ok = True
    reconstruction_ok = True

    expected_offset = 0
    reconstructed_parts = []

    for index, chunk in enumerate(group):

        start = chunk.get("start_offset")
        end = chunk.get("end_offset")
        chunk_text = chunk.get("text")

        if (
            not valid_integer(start)
            or not valid_integer(end)
            or start < 0
            or end < start
            or end > document_length
        ):

            offset_ok = False
            reconstruction_ok = False

            add_issue(
                issues,
                chunk.get("doc_id", ""),
                source,
                "offset_validation",
                "invalid_chunk_offsets",
                f"0 <= start <= end <= {document_length}",
                f"{start}, {end}"
            )

            continue

        if start != expected_offset:

            offset_ok = False

            if start > expected_offset:
                issue_type = "offset_gap"
            else:
                issue_type = "offset_overlap"

            add_issue(
                issues,
                chunk.get("doc_id", ""),
                source,
                "offset_coverage",
                issue_type,
                expected_offset,
                start
            )

        expected_offset = end

        if not isinstance(chunk_text, str):

            reconstruction_ok = False

            add_issue(
                issues,
                chunk.get("doc_id", ""),
                source,
                "text_validation",
                "invalid_chunk_text"
            )

            continue

        reconstructed_parts.append(chunk_text)

        # Vérification directe par slicing du document
        expected_text = document_text[start:end]

        if chunk_text != expected_text:

            reconstruction_ok = False

            add_issue(
                issues,
                chunk.get("doc_id", ""),
                source,
                "text_integrity",
                "chunk_text_does_not_match_document_slice",
                f"slice({start}:{end})",
                "text_mismatch"
            )

    # Vérification du début et de la fin du document

    if group:

        first_start = group[0].get("start_offset")
        last_end = group[-1].get("end_offset")

        row["first_offset"] = first_start
        row["last_offset"] = last_end

        if first_start != 0:

            offset_ok = False

            add_issue(
                issues,
                doc_id,
                source,
                "offset_coverage",
                "document_start_not_covered",
                0,
                first_start
            )

        if last_end != document_length:

            offset_ok = False

            add_issue(
                issues,
                doc_id,
                source,
                "offset_coverage",
                "document_end_not_covered",
                document_length,
                last_end
            )

    else:

        offset_ok = False
        reconstruction_ok = False

    # Reconstruction exacte par concaténation

    reconstructed_text = "".join(reconstructed_parts)

    if reconstructed_text != document_text:

        reconstruction_ok = False

        add_issue(
            issues,
            doc_id,
            source,
            "text_reconstruction",
            "document_reconstruction_mismatch",
            document_length,
            len(reconstructed_text)
        )

    row["offset_coverage"] = offset_ok
    row["exact_reconstruction"] = reconstruction_ok

    if offset_ok:
        offset_coverage_count += 1

    if reconstruction_ok:
        exact_reconstruction_count += 1

    # --------------------------------------------------------
    # 9.6 Vérification de la couverture des pages
    # --------------------------------------------------------

    page_spans = document.get("page_spans", [])

    expected_pages = set()

    if not isinstance(page_spans, list):

        add_issue(
            issues,
            doc_id,
            source,
            "page_coverage",
            "invalid_page_spans_structure"
        )

    else:

        for span in page_spans:

            if not isinstance(span, dict):

                add_issue(
                    issues,
                    doc_id,
                    source,
                    "page_coverage",
                    "invalid_page_span_entry"
                )

                continue

            page_number = span.get("page")

            if (
                valid_integer(page_number)
                and page_number > 0
            ):
                expected_pages.add(page_number)

            else:

                add_issue(
                    issues,
                    doc_id,
                    source,
                    "page_coverage",
                    "invalid_document_page_number",
                    "positive integer",
                    page_number
                )

    actual_pages = set()
    page_metadata_ok = True

    for chunk in group:

        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")

        if (
            not valid_integer(page_start)
            or not valid_integer(page_end)
            or page_start <= 0
            or page_end < page_start
        ):

            page_metadata_ok = False

            add_issue(
                issues,
                chunk.get("doc_id", ""),
                source,
                "page_coverage",
                "invalid_chunk_page_range",
                "positive page_start <= page_end",
                f"{page_start}, {page_end}"
            )

            continue

        actual_pages.update(
            range(page_start, page_end + 1)
        )

    missing_pages = expected_pages - actual_pages
    extra_pages = actual_pages - expected_pages

    page_ok = (
        page_metadata_ok
        and bool(expected_pages)
        and not missing_pages
        and not extra_pages
    )

    row["missing_pages"] = ";".join(
        str(page) for page in sorted(missing_pages)
    )

    row["extra_pages"] = ";".join(
        str(page) for page in sorted(extra_pages)
    )

    row["page_coverage"] = page_ok

    if missing_pages:

        add_issue(
            issues,
            doc_id,
            source,
            "page_coverage",
            "missing_document_pages",
            sorted(expected_pages),
            sorted(actual_pages)
        )

    if extra_pages:

        add_issue(
            issues,
            doc_id,
            source,
            "page_coverage",
            "chunks_reference_unknown_pages",
            sorted(expected_pages),
            sorted(actual_pages)
        )

    if page_ok:
        page_coverage_count += 1

    # --------------------------------------------------------
    # 9.7 Validité globale du document
    # --------------------------------------------------------

    document_valid = (
        source_ok
        and offset_ok
        and reconstruction_ok
        and page_ok
    )

    row["document_valid"] = document_valid

    if document_valid:
        valid_document_count += 1

    details.append(row)


# ============================================================
# 10. VERIFICATION DES CHUNKS SANS SOURCE DOCUMENTAIRE
# ============================================================

for chunk in chunks:

    source = chunk.get("source")

    if is_missing(source):
        continue

    if str(source) not in document_lookup:
        continue

    # Le chunk est déjà associé à un document.


# ============================================================
# 11. VERIFICATION DES IDENTIFIANTS DE CHUNKS
# ============================================================

chunk_ids = [
    str(chunk.get("chunk_id"))
    for chunk in chunks
    if not is_missing(chunk.get("chunk_id"))
]

chunk_id_counts = Counter(chunk_ids)

duplicate_chunk_ids = {
    chunk_id: count
    for chunk_id, count in chunk_id_counts.items()
    if count > 1
}

for chunk_id, count in duplicate_chunk_ids.items():

    add_issue(
        issues,
        "",
        "",
        "chunk_identifier",
        "duplicate_chunk_id",
        1,
        count
    )


# ============================================================
# 12. STATISTIQUES GLOBALES
# ============================================================

total_documents = len(documents)
total_indexed_documents = len(document_lookup)
total_chunks = len(chunks)

documents_without_chunks = (
    total_indexed_documents - documents_with_chunks
)

orphan_chunk_count = len(orphan_chunks)

issue_count = len(issues)

documents_with_issues = len(set(
    issue["source"]
    for issue in issues
    if issue["source"]
))

categories = dict(sorted(category_counter.items()))


# ============================================================
# 13. EXPORT CSV
# ============================================================

DETAIL_FIELDS = [
    "doc_id",
    "source",
    "document_char_count",
    "document_page_count",
    "chunk_count",
    "categories",
    "source_consistency",
    "exact_reconstruction",
    "offset_coverage",
    "page_coverage",
    "missing_pages",
    "extra_pages",
    "first_offset",
    "last_offset",
    "document_valid"
]

ISSUE_FIELDS = [
    "doc_id",
    "source",
    "check",
    "issue",
    "expected",
    "actual"
]

write_csv(
    DETAILS_FILE,
    details,
    DETAIL_FIELDS
)

write_csv(
    ISSUES_FILE,
    issues,
    ISSUE_FIELDS
)


# ============================================================
# 14. GENERATION DU RAPPORT TXT
# ============================================================

report_lines = []


def add(text=""):
    report_lines.append(str(text))


def section(title):
    add()
    add("=" * 78)
    add(title)
    add("=" * 78)


add("=" * 78)
add("RAPPORT D'EVALUATION DE LA COUVERTURE DOCUMENTAIRE")
add("STRUCTURE-AWARE CHUNKING V2.2")
add("=" * 78)

section("1. DONNEES GENERALES")

add(f"Documents reconstruits : {total_documents}")
add(f"Documents indexes : {total_indexed_documents}")
add(f"Chunks parents : {total_chunks}")
add(f"Chunks orphelins : {orphan_chunk_count}")

section("2. COUVERTURE DOCUMENTAIRE")

add(
    f"Documents avec chunks : "
    f"{documents_with_chunks}/{total_indexed_documents} "
    f"({percentage(documents_with_chunks, total_indexed_documents):.2f} %)"
)

add(
    f"Documents sans chunks : "
    f"{documents_without_chunks}"
)

add(
    f"Documents avec reconstruction exacte : "
    f"{exact_reconstruction_count}/{documents_with_chunks} "
    f"({percentage(exact_reconstruction_count, documents_with_chunks):.2f} %)"
)

section("3. COUVERTURE DES OFFSETS")

add(
    f"Documents avec offsets valides : "
    f"{offset_coverage_count}/{documents_with_chunks} "
    f"({percentage(offset_coverage_count, documents_with_chunks):.2f} %)"
)

section("4. COUVERTURE DES PAGES")

add(
    f"Documents avec couverture des pages valide : "
    f"{page_coverage_count}/{documents_with_chunks} "
    f"({percentage(page_coverage_count, documents_with_chunks):.2f} %)"
)

section("5. COHERENCE DES SOURCES")

add(
    f"Documents avec sources coherentes : "
    f"{source_consistency_count}/{documents_with_chunks} "
    f"({percentage(source_consistency_count, documents_with_chunks):.2f} %)"
)

section("6. DISTRIBUTION DES CATEGORIES")

for category, count in categories.items():

    add(
        f"{category} : {count} "
        f"({percentage(count, total_chunks):.2f} %)"
    )

section("7. INTEGRITE DES IDENTIFIANTS")

add(f"Identifiants de chunks uniques : {len(chunk_id_counts)}")
add(f"Identifiants de chunks dupliques : {len(duplicate_chunk_ids)}")

section("8. ANOMALIES")

add(f"Nombre total d'anomalies : {issue_count}")
add(f"Documents affectes : {documents_with_issues}")

if issues:

    issue_counter = Counter(
        issue["issue"] for issue in issues
    )

    add()
    add("REPARTITION DES ANOMALIES :")

    for issue_name, count in sorted(issue_counter.items()):

        add(f"- {issue_name} : {count}")

else:

    add("Aucune anomalie detectee.")

section("9. DOCUMENTS NON VALIDES")

invalid_documents = [
    row for row in details
    if not row["document_valid"]
]

if invalid_documents:

    for row in invalid_documents:

        add(
            f"{row['source']} | "
            f"Chunks : {row['chunk_count']} | "
            f"Reconstruction : {row['exact_reconstruction']} | "
            f"Offsets : {row['offset_coverage']} | "
            f"Pages : {row['page_coverage']} | "
            f"Sources : {row['source_consistency']}"
        )

else:

    add("Aucun document non valide.")

section("10. FICHIERS GENERES")

add(str(REPORT_FILE))
add(str(DETAILS_FILE))
add(str(ISSUES_FILE))

section("11. VERDICT GLOBAL")

global_pass = (
    total_indexed_documents == total_documents
    and documents_with_chunks == total_indexed_documents
    and orphan_chunk_count == 0
    and exact_reconstruction_count == total_indexed_documents
    and offset_coverage_count == total_indexed_documents
    and page_coverage_count == total_indexed_documents
    and source_consistency_count == total_indexed_documents
    and valid_document_count == total_indexed_documents
    and issue_count == 0
)

if global_pass:

    add("RESULTAT : PASS")
    add("La couverture documentaire est valide.")

else:

    add("RESULTAT : ATTENTION")
    add("Des anomalies ont ete detectees.")
    add("Consulter les fichiers CSV pour identifier les problemes.")


with open(
    REPORT_FILE,
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(report_lines))


# ============================================================
# 15. AFFICHAGE FINAL
# ============================================================

print("\n" + "=" * 78)
print("RESULTATS DE L'EVALUATION")
print("=" * 78)

print(
    f"\nDocuments indexes : "
    f"{total_indexed_documents}/{total_documents}"
)

print(
    f"Documents avec chunks : "
    f"{documents_with_chunks}/{total_indexed_documents}"
)

print(
    f"Chunks parents : {total_chunks}"
)

print(
    f"Chunks orphelins : {orphan_chunk_count}"
)

print(
    f"Reconstruction exacte : "
    f"{exact_reconstruction_count}/{documents_with_chunks}"
)

print(
    f"Couverture offsets : "
    f"{offset_coverage_count}/{documents_with_chunks}"
)

print(
    f"Couverture pages : "
    f"{page_coverage_count}/{documents_with_chunks}"
)

print(
    f"Cohérence sources : "
    f"{source_consistency_count}/{documents_with_chunks}"
)

print(
    f"Documents valides : "
    f"{valid_document_count}/{total_indexed_documents}"
)

print(
    f"\nAnomalies detectees : {issue_count}"
)

print("\nFICHIERS GENERES :")
print(REPORT_FILE)
print(DETAILS_FILE)
print(ISSUES_FILE)

print("\n" + "=" * 78)

if global_pass:
    print("RESULTAT FINAL : PASS")
else:
    print("RESULTAT FINAL : ATTENTION")

print("=" * 78)