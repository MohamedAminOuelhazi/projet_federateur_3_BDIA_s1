from pathlib import Path
import json
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

PARENT_FILE = (
    ROOT / "chunking" / "structure_aware"
    / "reports" / "structure_aware_chunks_v2_2.jsonl"
)

CHILD_FILE = (
    ROOT / "chunking" / "structure_aware"
    / "reports" / "adaptive_subchunks_v2_2.jsonl"
)

REPORT_DIR = (
    ROOT / "chunking" / "structure_aware"
    / "evaluation" / "reports"
)

OUTPUT_REPORT = REPORT_DIR / "parent_child_consistency_report_v1.txt"
OUTPUT_DETAILS = REPORT_DIR / "parent_child_consistency_details_v1.csv"
OUTPUT_ISSUES = REPORT_DIR / "parent_child_consistency_issues_v1.csv"


# ============================================================
# OUTILS
# ============================================================

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"JSON invalide dans {path}, ligne {line_number}: {error}"
                )

    return records


def is_missing(value):
    return value is None or (
        isinstance(value, str) and not value.strip()
    )


def to_int(value):
    try:
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def add_issue(
    issues,
    parent_id,
    child_id,
    source,
    category,
    check,
    problem,
    expected="",
    actual=""
):
    issues.append({
        "parent_chunk_id": parent_id,
        "child_chunk_id": child_id,
        "source": source,
        "category": category,
        "check": check,
        "problem": problem,
        "expected": str(expected),
        "actual": str(actual)
    })


# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 78)
print("EVALUATION DE LA COHERENCE PARENT-CHILD")
print("STRUCTURE-AWARE CHUNKING V2.2")
print("=" * 78)

if not PARENT_FILE.exists():
    raise FileNotFoundError(f"Fichier parent introuvable : {PARENT_FILE}")

if not CHILD_FILE.exists():
    raise FileNotFoundError(f"Fichier enfant introuvable : {CHILD_FILE}")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

parents = load_jsonl(PARENT_FILE)
children = load_jsonl(CHILD_FILE)

print("\nChunks parents charges :", len(parents))
print("Subchunks enfants charges :", len(children))

if not parents or not children:
    raise ValueError("Un des fichiers JSONL est vide.")

parent_df = pd.DataFrame(parents)
child_df = pd.DataFrame(children)

issues = []
details = []

# ============================================================
# 1. IDENTIFIANTS PARENTS
# ============================================================

if "chunk_id" not in parent_df.columns:
    raise ValueError("Le fichier parent ne contient pas chunk_id.")

if "parent_chunk_id" not in child_df.columns:
    raise ValueError("Le fichier enfant ne contient pas parent_chunk_id.")

parent_ids = parent_df["chunk_id"].astype(str)

duplicate_parent_ids = parent_ids[parent_ids.duplicated(keep=False)]

for parent_id in duplicate_parent_ids.unique():
    add_issue(
        issues,
        parent_id,
        "",
        "",
        "",
        "parent_id",
        "duplicate_parent_chunk_id"
    )

parent_lookup = {}

for parent in parents:
    parent_id = parent.get("chunk_id")

    if not is_missing(parent_id):
        parent_lookup[str(parent_id)] = parent

# ============================================================
# 2. REGROUPEMENT DES ENFANTS PAR PARENT
# ============================================================

children_by_parent = {}

for child in children:
    parent_id = child.get("parent_chunk_id")

    if is_missing(parent_id):
        add_issue(
            issues,
            "",
            child.get("chunk_id", ""),
            child.get("source", ""),
            child.get("category", ""),
            "parent_reference",
            "missing_parent_chunk_id"
        )
        continue

    parent_id = str(parent_id)
    children_by_parent.setdefault(parent_id, []).append(child)

# Enfants faisant référence à un parent inexistant
for parent_id, group in children_by_parent.items():
    if parent_id not in parent_lookup:
        for child in group:
            add_issue(
                issues,
                parent_id,
                child.get("chunk_id", ""),
                child.get("source", ""),
                child.get("category", ""),
                "parent_reference",
                "parent_not_found"
            )

# ============================================================
# 3. CONTROLES POUR CHAQUE PARENT
# ============================================================

matched_parent_count = 0
parents_without_children = 0
reconstruction_pass = 0
offset_continuity_pass = 0
metadata_pass = 0

for parent_id, parent in parent_lookup.items():

    group = children_by_parent.get(parent_id, [])

    source = parent.get("source", "")
    category = parent.get("category", "")
    parent_text = parent.get("text")

    group = sorted(
        group,
        key=lambda item: (
            to_int(item.get("subchunk_index"))
            if to_int(item.get("subchunk_index")) is not None
            else -1
        )
    )

    actual_count = len(group)

    row = {
        "parent_chunk_id": parent_id,
        "source": source,
        "category": category,
        "parent_char_count": (
            len(parent_text) if isinstance(parent_text, str) else None
        ),
        "actual_child_count": actual_count,
        "declared_child_count": "",
        "child_ids": "|".join(
            str(child.get("chunk_id", "")) for child in group
        ),
        "reconstruction_match": False,
        "offset_continuity": False,
        "offset_coverage": False,
        "metadata_consistency": False,
        "parent_status": "review"
    }

    if actual_count == 0:
        parents_without_children += 1

        add_issue(
            issues,
            parent_id,
            "",
            source,
            category,
            "child_count",
            "parent_without_children",
            "at_least_one_child",
            0
        )

        details.append(row)
        continue

    matched_parent_count += 1

    # --------------------------------------------------------
    # 3.1 Nombre d'enfants déclaré
    # --------------------------------------------------------

    declared_counts = [
        to_int(child.get("subchunk_count"))
        for child in group
    ]

    valid_counts = [x for x in declared_counts if x is not None]

    if len(valid_counts) != actual_count:
        add_issue(
            issues,
            parent_id,
            "",
            source,
            category,
            "subchunk_count",
            "missing_or_invalid_declared_count",
            actual_count,
            declared_counts
        )

    elif len(set(valid_counts)) != 1:
        add_issue(
            issues,
            parent_id,
            "",
            source,
            category,
            "subchunk_count",
            "inconsistent_declared_counts",
            "one common value",
            valid_counts
        )

    else:
        declared_count = valid_counts[0]
        row["declared_child_count"] = declared_count

        if declared_count != actual_count:
            add_issue(
                issues,
                parent_id,
                "",
                source,
                category,
                "subchunk_count",
                "declared_count_differs_from_actual_count",
                declared_count,
                actual_count
            )

    # --------------------------------------------------------
    # 3.2 Index des enfants
    # --------------------------------------------------------

    indices = [to_int(child.get("subchunk_index")) for child in group]

    if any(index is None for index in indices):
        add_issue(
            issues,
            parent_id,
            "",
            source,
            category,
            "subchunk_index",
            "missing_or_invalid_child_index",
            "integer indices",
            indices
        )

    else:
        if len(set(indices)) != len(indices):
            add_issue(
                issues,
                parent_id,
                "",
                source,
                category,
                "subchunk_index",
                "duplicate_child_indices",
                "unique indices",
                indices
            )

        zero_based = list(range(actual_count))
        one_based = list(range(1, actual_count + 1))

        if sorted(indices) not in [zero_based, one_based]:
            add_issue(
                issues,
                parent_id,
                "",
                source,
                category,
                "subchunk_index",
                "non_contiguous_child_indices",
                f"{zero_based} or {one_based}",
                sorted(indices)
            )

    # --------------------------------------------------------
    # 3.3 Cohérence documentaire et catégorielle
    # --------------------------------------------------------

    metadata_errors_before = len(issues)

    for child in group:
        child_id = child.get("chunk_id", "")

        for field in ["doc_id", "source", "category"]:
            parent_value = parent.get(field)
            child_value = child.get(field)

            if (
                not is_missing(parent_value)
                and not is_missing(child_value)
                and str(parent_value) != str(child_value)
            ):
                add_issue(
                    issues,
                    parent_id,
                    child_id,
                    source,
                    category,
                    "metadata_" + field,
                    "parent_child_value_mismatch",
                    parent_value,
                    child_value
                )

        if not is_missing(child.get("parent_chunk_id")):
            if str(child["parent_chunk_id"]) != parent_id:
                add_issue(
                    issues,
                    parent_id,
                    child_id,
                    source,
                    category,
                    "parent_reference",
                    "incorrect_parent_reference",
                    parent_id,
                    child["parent_chunk_id"]
                )

    metadata_errors_after = len(issues)

    row["metadata_consistency"] = (
        metadata_errors_after == metadata_errors_before
    )

    if row["metadata_consistency"]:
        metadata_pass += 1

    # --------------------------------------------------------
    # 3.4 Reconstruction exacte du texte parent
    # --------------------------------------------------------

    child_texts = [child.get("text") for child in group]

    if (
        isinstance(parent_text, str)
        and all(isinstance(text, str) for text in child_texts)
    ):
        reconstructed_text = "".join(child_texts)

        if reconstructed_text == parent_text:
            row["reconstruction_match"] = True
            reconstruction_pass += 1
        else:
            add_issue(
                issues,
                parent_id,
                "",
                source,
                category,
                "text_reconstruction",
                "concatenated_children_differ_from_parent",
                len(parent_text),
                len(reconstructed_text)
            )
    else:
        add_issue(
            issues,
            parent_id,
            "",
            source,
            category,
            "text_reconstruction",
            "missing_or_invalid_parent_or_child_text"
        )

    # --------------------------------------------------------
    # 3.5 Continuité des offsets entre enfants
    # --------------------------------------------------------

    offset_values = []
    offsets_valid = True

    for child in group:
        start = to_int(child.get("start_offset"))
        end = to_int(child.get("end_offset"))

        if start is None or end is None or end < start:
            offsets_valid = False
            break

        offset_values.append((start, end))

    if offsets_valid and offset_values:
        continuity_ok = True

        for i in range(len(offset_values) - 1):
            current_end = offset_values[i][1]
            next_start = offset_values[i + 1][0]

            if current_end != next_start:
                continuity_ok = False

                add_issue(
                    issues,
                    parent_id,
                    group[i + 1].get("chunk_id", ""),
                    source,
                    category,
                    "offset_continuity",
                    "gap_or_overlap_between_children",
                    current_end,
                    next_start
                )

        row["offset_continuity"] = continuity_ok

        if continuity_ok:
            offset_continuity_pass += 1
    else:
        continuity_ok = False

        add_issue(
            issues,
            parent_id,
            "",
            source,
            category,
            "offset_continuity",
            "invalid_child_offsets"
        )

    # --------------------------------------------------------
    # 3.6 Couverture des offsets du parent
    # --------------------------------------------------------

    parent_start = to_int(parent.get("start_offset"))
    parent_end = to_int(parent.get("end_offset"))

    if (
        offsets_valid
        and parent_start is not None
        and parent_end is not None
    ):
        first_start = offset_values[0][0]
        last_end = offset_values[-1][1]

        coverage_ok = (
            first_start == parent_start
            and last_end == parent_end
        )

        row["offset_coverage"] = coverage_ok

        if not coverage_ok:
            add_issue(
                issues,
                parent_id,
                "",
                source,
                category,
                "offset_coverage",
                "children_do_not_cover_parent_offsets",
                f"{parent_start}-{parent_end}",
                f"{first_start}-{last_end}"
            )
    else:
        add_issue(
            issues,
            parent_id,
            "",
            source,
            category,
            "offset_coverage",
            "parent_or_child_offsets_unavailable"
        )

    # --------------------------------------------------------
    # 3.7 Longueur du texte et char_count
    # --------------------------------------------------------

    if isinstance(parent_text, str):
        parent_char_count = to_int(parent.get("char_count"))

        if (
            parent_char_count is not None
            and parent_char_count != len(parent_text)
        ):
            add_issue(
                issues,
                parent_id,
                "",
                source,
                category,
                "parent_char_count",
                "parent_char_count_differs_from_text_length",
                len(parent_text),
                parent_char_count
            )

    for child in group:
        child_text = child.get("text")
        child_char_count = to_int(child.get("char_count"))

        if (
            isinstance(child_text, str)
            and child_char_count is not None
            and child_char_count != len(child_text)
        ):
            add_issue(
                issues,
                parent_id,
                child.get("chunk_id", ""),
                source,
                category,
                "child_char_count",
                "child_char_count_differs_from_text_length",
                len(child_text),
                child_char_count
            )

    # --------------------------------------------------------
    # 3.8 Statut global du parent
    # --------------------------------------------------------

    parent_issues = [
        issue for issue in issues
        if issue["parent_chunk_id"] == parent_id
    ]

    if not parent_issues:
        row["parent_status"] = "valid"
    else:
        row["parent_status"] = "review"

    details.append(row)


# ============================================================
# 4. SYNTHESE DES ENFANTS ORPHELINS
# ============================================================

orphan_children = []

for parent_id, group in children_by_parent.items():
    if parent_id not in parent_lookup:
        orphan_children.extend(group)

# ============================================================
# 5. TABLEAUX DE RESULTATS
# ============================================================

details_df = pd.DataFrame(details)

issues_df = pd.DataFrame(
    issues,
    columns=[
        "parent_chunk_id",
        "child_chunk_id",
        "source",
        "category",
        "check",
        "problem",
        "expected",
        "actual"
    ]
)

if len(details_df):
    valid_parent_count = int(
        (details_df["parent_status"] == "valid").sum()
    )
else:
    valid_parent_count = 0

if len(issues_df):
    affected_parents = issues_df["parent_chunk_id"].nunique()
    affected_children = issues_df["child_chunk_id"].replace(
        "", pd.NA
    ).nunique()
else:
    affected_parents = 0
    affected_children = 0

# ============================================================
# 6. ANALYSE PAR CATEGORIE
# ============================================================

category_results = []

for category, group in details_df.groupby("category", dropna=False):
    category_results.append({
        "category": category,
        "parent_count": len(group),
        "valid_parents": int((group["parent_status"] == "valid").sum()),
        "reconstruction_pass": int(group["reconstruction_match"].sum()),
        "offset_continuity_pass": int(group["offset_continuity"].sum()),
        "offset_coverage_pass": int(group["offset_coverage"].sum()),
        "metadata_consistency_pass": int(
            group["metadata_consistency"].sum()
        )
    })

category_df = pd.DataFrame(category_results)

# ============================================================
# 7. EXPORT CSV
# ============================================================

details_df.to_csv(
    OUTPUT_DETAILS,
    index=False,
    encoding="utf-8-sig"
)

issues_df.to_csv(
    OUTPUT_ISSUES,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 8. GENERATION DU RAPPORT
# ============================================================

lines = []


def add(*texts):
    for text in texts:
        lines.append(str(text))


def section(title):
    add()
    add("=" * 78)
    add(title)
    add("=" * 78)


add("=" * 78)
add("RAPPORT DE COHERENCE PARENT-CHILD")
add("STRUCTURE-AWARE CHUNKING V2.2")
add("=" * 78)

section("1. DONNEES ANALYSEES")
add(f"Chunks parents : {len(parents)}")
add(f"Subchunks enfants : {len(children)}")
add(f"Parents avec au moins un enfant : {matched_parent_count}")
add(f"Parents sans enfant : {parents_without_children}")
add(f"Enfants orphelins : {len(orphan_children)}")

section("2. RESULTATS GLOBAUX")
add(f"Parents valides : {valid_parent_count}/{len(parents)}")
add(f"Parents avec anomalies : {affected_parents}")
add(f"Enfants concernes par les anomalies : {affected_children}")
add(f"Nombre total d'anomalies : {len(issues_df)}")

section("3. RECONSTRUCTION DU TEXTE")
add(f"Parents reconstruits exactement : {reconstruction_pass}/{matched_parent_count}")

section("4. CONTINUITE DES OFFSETS")
add(f"Parents avec offsets continus : {offset_continuity_pass}/{matched_parent_count}")

section("5. COUVERTURE DES OFFSETS")
if len(details_df):
    coverage_pass = int(details_df["offset_coverage"].sum())
else:
    coverage_pass = 0

add(f"Parents dont les enfants couvrent les offsets : {coverage_pass}/{matched_parent_count}")

section("6. COHERENCE DES METADONNEES")
add(f"Parents avec metadonnees coherentes : {metadata_pass}/{matched_parent_count}")

section("7. RESULTATS PAR CATEGORIE")

if len(category_df):
    for _, row in category_df.iterrows():
        add(
            f"{row['category']}: "
            f"{row['valid_parents']}/{row['parent_count']} parents valides, "
            f"reconstruction={row['reconstruction_pass']}, "
            f"continuite={row['offset_continuity_pass']}, "
            f"couverture={row['offset_coverage_pass']}, "
            f"metadata={row['metadata_consistency_pass']}"
        )

section("8. TYPES D'ANOMALIES")

if len(issues_df):
    for problem, count in issues_df["problem"].value_counts().items():
        add(f"{problem}: {count}")
else:
    add("Aucune anomalie detectee.")

section("9. DETAIL DES ANOMALIES")

if len(issues_df):
    for _, row in issues_df.head(150).iterrows():
        add(
            f"{row['parent_chunk_id']} | "
            f"{row['child_chunk_id']} | "
            f"{row['check']} | {row['problem']} | "
            f"attendu={row['expected']} | reel={row['actual']}"
        )
else:
    add("Aucun detail : aucune anomalie.")

section("10. CONCLUSION")

if (
    len(issues_df) == 0
    and len(parents) == len(details_df)
    and len(orphan_children) == 0
):
    add("PASS : toutes les relations parent-enfant sont coherentes.")
else:
    add(
        "VERIFICATION NECESSAIRE : des anomalies ont ete detectees "
        "ou certains parents/enfants ne sont pas correctement relies."
    )

add(
    "La reconstruction exacte du texte est verifiee par concatenation "
    "des enfants tries selon subchunk_index."
)
add(
    "Les offsets sont verifies en utilisant une convention de fin exclusive "
    "et une subdivision sans overlap."
)
add(
    "Cette evaluation verifie la coherence technique parent-enfant ; "
    "elle ne constitue pas une validation semantique juridique."
)

add()
add("=" * 78)
add("FIN DU RAPPORT")
add("=" * 78)

OUTPUT_REPORT.write_text(
    "\n".join(lines),
    encoding="utf-8"
)

# ============================================================
# 11. AFFICHAGE CONSOLE
# ============================================================

print("\n========== RESULTATS GLOBAUX ==========")
print("Parents :", len(parents))
print("Enfants :", len(children))
print("Parents avec enfants :", matched_parent_count)
print("Parents sans enfants :", parents_without_children)
print("Enfants orphelins :", len(orphan_children))
print("Parents valides :", valid_parent_count)
print("Parents avec anomalies :", affected_parents)
print("Nombre total d'anomalies :", len(issues_df))

print("\n========== CONTROLES ==========")
print(
    "Reconstruction exacte :",
    f"{reconstruction_pass}/{matched_parent_count}"
)
print(
    "Continuite des offsets :",
    f"{offset_continuity_pass}/{matched_parent_count}"
)
print(
    "Couverture des offsets :",
    f"{coverage_pass}/{matched_parent_count}"
)
print(
    "Coherence des metadonnees :",
    f"{metadata_pass}/{matched_parent_count}"
)

print("\n========== FICHIERS CREES ==========")
print("Rapport :", OUTPUT_REPORT)
print("Details :", OUTPUT_DETAILS)
print("Anomalies :", OUTPUT_ISSUES)

print("\nSTATUT :", (
    "PASS"
    if (
        len(issues_df) == 0
        and len(parents) == len(details_df)
        and len(orphan_children) == 0
    )
    else "VERIFICATION NECESSAIRE"
))
