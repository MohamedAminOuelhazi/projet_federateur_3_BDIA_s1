
import csv
import json
import re
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict
from difflib import SequenceMatcher


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent

REPORTS_DIR = BASE_DIR / "reports"

INPUT_ANNOTATIONS = (
    REPORTS_DIR / "ground_types_final_annotated.csv"
)

INPUT_PAGES = (
    PROJECT_DIR / "extraction" / "extracted_pages.jsonl"
)

OUTPUT_AUDIT = (
    REPORTS_DIR / "ground_boundaries_validation.csv"
)

OUTPUT_SUMMARY = (
    REPORTS_DIR / "ground_boundaries_validation_summary.csv"
)

OUTPUT_DUPLICATES = (
    REPORTS_DIR / "ground_boundary_duplicate_positions.csv"
)

MARKER = "عن المطعن"

BOUNDARY_LABELS = {
    "individual_ground",
    "grouped_ground",
}

NON_BOUNDARY_LABELS = {
    "ground_response",
    "not_a_boundary",
}

VALID_LABELS = (
    BOUNDARY_LABELS
    | NON_BOUNDARY_LABELS
    | {"unreadable_ocr"}
)

# Seuil indicatif pour le rapprochement du contexte.
# Les résultats faibles restent à vérifier manuellement.
CONTEXT_CONFIDENCE_THRESHOLD = 0.55

# Nombre de caractères conservés autour d'une frontière.
SNIPPET_SIZE = 180


# ============================================================
# NORMALISATION ARABE AVEC CONSERVATION DES POSITIONS
# ============================================================

def normalize_with_mapping(text):
    """
    Normalise le texte tout en conservant une correspondance
    entre chaque caractère normalisé et sa position originale.

    Normalisation :
    - NFKC
    - suppression du tatweel
    - normalisation des variantes d'alef
    - réduction des espaces
    """

    normalized = []
    positions = []

    alef_map = str.maketrans({
        "إ": "ا",
        "أ": "ا",
        "آ": "ا",
        "ٱ": "ا",
    })

    for original_index, char in enumerate(text):

        char = unicodedata.normalize("NFKC", char)

        char = char.translate(alef_map)

        for normalized_char in char:

            if normalized_char == "ـ":
                continue

            if normalized_char.isspace():

                if not normalized:
                    continue

                if normalized[-1] == " ":
                    continue

                normalized.append(" ")
                positions.append(original_index)

            else:
                normalized.append(normalized_char)
                positions.append(original_index)

    return "".join(normalized), positions


def normalize_text(text):
    return normalize_with_mapping(text)[0]


# ============================================================
# CHARGEMENT DES FICHIERS
# ============================================================

def load_csv(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            raise ValueError(
                f"CSV sans en-têtes : {path}"
            )

        return list(reader), reader.fieldnames


def load_pages(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {path}"
        )

    pages = {}

    with open(path, "r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                print(
                    f"JSON invalide ligne {line_number}: {error}"
                )
                continue

            source = str(record.get("source", "")).strip()
            page = str(record.get("page", "")).strip()
            text = record.get("text", "")

            if not source or not page:
                continue

            key = (source, page)

            pages[key] = str(text)

    return pages


def save_csv(path, rows, fieldnames):

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# RECHERCHE DES POSITIONS DU MARQUEUR
# ============================================================

def find_all_occurrences(text, marker):

    positions = []
    start = 0

    while True:

        index = text.find(marker, start)

        if index == -1:
            break

        positions.append(index)
        start = index + 1

    return positions


def context_score(
    normalized_page,
    normalized_context,
    marker_position,
    marker_length
):
    """
    Compare le contexte annoté au contexte réel de la page.

    La comparaison se fait séparément avant et après le marqueur.
    """

    context_marker_position = normalized_context.find(
        normalize_text(MARKER)
    )

    if context_marker_position == -1:
        return 0.0

    context_before = normalized_context[
        max(0, context_marker_position - 100):
        context_marker_position
    ]

    context_after_start = (
        context_marker_position
        + len(normalize_text(MARKER))
    )

    context_after = normalized_context[
        context_after_start:
        context_after_start + 140
    ]

    page_before = normalized_page[
        max(0, marker_position - len(context_before)):
        marker_position
    ]

    page_after = normalized_page[
        marker_position + marker_length:
        marker_position + marker_length + len(context_after)
    ]

    scores = []

    if context_before:
        scores.append(
            SequenceMatcher(
                None,
                context_before,
                page_before
            ).ratio()
        )

    if context_after:
        scores.append(
            SequenceMatcher(
                None,
                context_after,
                page_after
            ).ratio()
        )

    if not scores:
        return 0.0

    return sum(scores) / len(scores)


def locate_marker(row, page_text):

    normalized_page, mapping = normalize_with_mapping(
        page_text
    )

    marker = normalize_text(
        row.get("matched_text", "") or MARKER
    )

    if not marker:
        marker = normalize_text(MARKER)

    candidates = find_all_occurrences(
        normalized_page,
        marker
    )

    if not candidates:
        return {
            "status": "marker_not_found",
            "start_offset": "",
            "end_offset": "",
            "score": 0.0,
            "candidate_count": 0,
        }

    normalized_context = normalize_text(
        row.get("context", "")
    )

    scored_candidates = []

    for candidate in candidates:

        score = context_score(
            normalized_page,
            normalized_context,
            candidate,
            len(marker)
        )

        scored_candidates.append(
            (candidate, score)
        )

    scored_candidates.sort(
        key=lambda item: item[1],
        reverse=True
    )

    best_position, best_score = scored_candidates[0]

    second_score = (
        scored_candidates[1][1]
        if len(scored_candidates) > 1
        else 0.0
    )

    # Si le marqueur est unique, sa position est connue.
    if len(candidates) == 1:
        status = "unique_marker"

    # Plusieurs positions : il faut un contexte suffisamment distinctif.
    elif (
        best_score >= CONTEXT_CONFIDENCE_THRESHOLD
        and best_score - second_score >= 0.05
    ):
        status = "context_matched"

    else:
        status = "ambiguous_position"

    original_start = mapping[best_position]

    original_end_normalized = (
        best_position + len(marker) - 1
    )

    original_end = (
        mapping[original_end_normalized] + 1
    )

    return {
        "status": status,
        "start_offset": original_start,
        "end_offset": original_end,
        "score": round(best_score, 4),
        "candidate_count": len(candidates),
    }


# ============================================================
# CLASSIFICATION DES FRONTIERES
# ============================================================

def determine_boundary_action(label):

    if label in BOUNDARY_LABELS:
        return "create_boundary"

    if label == "ground_response":
        return "keep_as_context_no_boundary"

    if label == "not_a_boundary":
        return "ignore"

    if label == "unreadable_ocr":
        return "manual_review"

    return "manual_review"


def extract_snippets(text, start_offset):

    if start_offset == "":
        return "", ""

    start = int(start_offset)

    before = text[
        max(0, start - SNIPPET_SIZE):
        start
    ]

    after = text[
        start:
        start + SNIPPET_SIZE
    ]

    return before, after


# ============================================================
# VALIDATION PRINCIPALE
# ============================================================

def main():

    print("\n========== VALIDATION DES FRONTIERES ==========\n")

    annotations, annotation_fields = load_csv(
        INPUT_ANNOTATIONS
    )

    pages = load_pages(INPUT_PAGES)

    print(
        f"Annotations chargées : {len(annotations)}"
    )

    print(
        f"Pages extraites chargées : {len(pages)}"
    )

    required_columns = {
        "source",
        "page",
        "final_label",
        "matched_text",
        "context",
    }

    missing_columns = (
        required_columns - set(annotation_fields)
    )

    if missing_columns:
        raise ValueError(
            f"Colonnes manquantes : {sorted(missing_columns)}"
        )

    audit_rows = []
    duplicate_groups = defaultdict(list)

    missing_pages = 0
    invalid_labels = 0

    # ========================================================
    # TRAITEMENT DES OCCURRENCES
    # ========================================================

    for index, row in enumerate(annotations, start=1):

        source = str(row.get("source", "")).strip()
        page = str(row.get("page", "")).strip()
        label = str(row.get("final_label", "")).strip()

        page_key = (source, page)

        result = dict(row)

        if label not in VALID_LABELS:
            invalid_labels += 1

            result.update({
                "position_status": "invalid_label",
                "start_offset": "",
                "end_offset": "",
                "context_match_score": "",
                "page_marker_occurrences": 0,
                "line_number": "",
                "boundary_action": "manual_review",
                "before_marker": "",
                "after_marker": "",
            })

            audit_rows.append(result)
            continue

        page_text = pages.get(page_key)

        if page_text is None:

            missing_pages += 1

            result.update({
                "position_status": "page_not_found",
                "start_offset": "",
                "end_offset": "",
                "context_match_score": "",
                "page_marker_occurrences": 0,
                "line_number": "",
                "boundary_action": "manual_review",
                "before_marker": "",
                "after_marker": "",
            })

            audit_rows.append(result)
            continue

        location = locate_marker(row, page_text)

        start_offset = location["start_offset"]

        if start_offset != "":

            line_number = (
                page_text[:int(start_offset)].count("\n") + 1
            )

            before, after = extract_snippets(
                page_text,
                start_offset
            )

        else:
            line_number = ""
            before = ""
            after = ""

        action = determine_boundary_action(label)

        result.update({
            "position_status": location["status"],
            "start_offset": start_offset,
            "end_offset": location["end_offset"],
            "context_match_score": location["score"],
            "page_marker_occurrences": location["candidate_count"],
            "line_number": line_number,
            "boundary_action": action,
            "before_marker": before,
            "after_marker": after,
        })

        # Enregistrer les positions pour détecter les doublons.
        if start_offset != "":

            duplicate_key = (
                source,
                page,
                str(start_offset),
                str(location["end_offset"]),
            )

            duplicate_groups[duplicate_key].append(
                result
            )

        audit_rows.append(result)

    # ========================================================
    # DETECTION DES DOUBLONS DE POSITION
    # ========================================================

    duplicate_rows = []

    for key, occurrences in duplicate_groups.items():

        if len(occurrences) <= 1:
            continue

        source, page, start, end = key

        labels = [
            item.get("final_label", "")
            for item in occurrences
        ]

        duplicate_rows.append({
            "source": source,
            "page": page,
            "start_offset": start,
            "end_offset": end,
            "occurrence_count": len(occurrences),
            "labels": " | ".join(labels),
            "matched_texts": " | ".join(
                item.get("matched_text", "")
                for item in occurrences
            ),
            "contexts": " || ".join(
                item.get("context", "")
                for item in occurrences
            ),
            "review_required": "YES",
        })

    # ========================================================
    # STATISTIQUES
    # ========================================================

    position_counts = Counter(
        row["position_status"]
        for row in audit_rows
    )

    action_counts = Counter(
        row["boundary_action"]
        for row in audit_rows
    )

    label_counts = Counter(
        row.get("final_label", "")
        for row in audit_rows
    )

    print("\n========== CONTROLES ==========")

    print(
        f"Pages introuvables : {missing_pages}"
    )

    print(
        f"Labels invalides : {invalid_labels}"
    )

    print(
        f"Positions dupliquées : {len(duplicate_rows)} groupes"
    )

    print("\n========== LOCALISATION DES MARQUEURS ==========")

    for status, count in sorted(position_counts.items()):
        print(f"{status:24s}: {count}")

    print("\n========== ACTIONS DE CHUNKING ==========")

    for action, count in sorted(action_counts.items()):
        print(f"{action:32s}: {count}")

    print("\n========== LABELS FINAUX ==========")

    for label, count in sorted(label_counts.items()):
        print(f"{label:24s}: {count}")

    # ========================================================
    # EXPORT DES RESULTATS
    # ========================================================

    output_fields = list(annotation_fields)

    extra_fields = [
        "position_status",
        "start_offset",
        "end_offset",
        "context_match_score",
        "page_marker_occurrences",
        "line_number",
        "boundary_action",
        "before_marker",
        "after_marker",
    ]

    for field in extra_fields:
        if field not in output_fields:
            output_fields.append(field)

    save_csv(
        OUTPUT_AUDIT,
        audit_rows,
        output_fields
    )

    duplicate_fields = [
        "source",
        "page",
        "start_offset",
        "end_offset",
        "occurrence_count",
        "labels",
        "matched_texts",
        "contexts",
        "review_required",
    ]

    save_csv(
        OUTPUT_DUPLICATES,
        duplicate_rows,
        duplicate_fields
    )

    summary_rows = []

    for label in sorted(VALID_LABELS):

        count = label_counts.get(label, 0)

        summary_rows.append({
            "label": label,
            "count": count,
            "boundary_action": determine_boundary_action(label),
        })

    save_csv(
        OUTPUT_SUMMARY,
        summary_rows,
        [
            "label",
            "count",
            "boundary_action",
        ]
    )

    print("\n========== EXPORT TERMINE ==========")

    print(f"Audit : {OUTPUT_AUDIT}")
    print(f"Résumé : {OUTPUT_SUMMARY}")
    print(f"Doublons : {OUTPUT_DUPLICATES}")

    print("\nValidation terminée.")


if __name__ == "__main__":
    main()
