from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

INPUT_FILE = (
    ROOT / "chunking" / "structure_aware"
    / "reports" / "adaptive_subchunks_v2_2.jsonl"
)

REPORT_DIR = (
    ROOT / "chunking" / "structure_aware"
    / "evaluation" / "reports"
)

OUTPUT_REPORT = REPORT_DIR / "metadata_completeness_report_v1.txt"
OUTPUT_DETAILS = REPORT_DIR / "metadata_completeness_details_v1.csv"

EXPECTED_CATEGORIES = [
    "individual_ground",
    "grouped_ground",
    "initial_context",
    "unsegmented_document"
]

# Champs indispensables à l'identification et à la traçabilité
CORE_FIELDS = [
    "chunk_id",
    "parent_chunk_id",
    "doc_id",
    "source",
    "category",
    "text",
    "char_count",
    "start_offset",
    "end_offset",
    "page_start",
    "page_end",
    "subchunk_index",
    "subchunk_count",
    "is_subdivided",
    "subdivision_method"
]

# Champs complémentaires à surveiller
OPTIONAL_FIELDS = [
    "ground_type",
    "boundary_id",
    "page",
    "evaluation_role",
    "segmentation_status",
    "subdivision_quality",
    "adaptive_target_chars",
    "adaptive_max_chars",
    "adaptive_min_chars"
]

VALID_CATEGORIES = set(EXPECTED_CATEGORIES)
VALID_METHODS = {"not_split", "structural"}

# ============================================================
# CHARGEMENT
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
                    f"JSON invalide ligne {line_number}: {error}"
                )

    return records


def is_missing(value):
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def parse_bool(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"true", "1", "yes"}:
            return True
        if value in {"false", "0", "no"}:
            return False

    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)

    return None


def add_issue(issues, row, field, problem, value=None):
    issues.append({
        "chunk_id": row.get("chunk_id"),
        "source": row.get("source"),
        "category": row.get("category"),
        "field": field,
        "problem": problem,
        "value": str(value) if value is not None else ""
    })


# ============================================================
# EXECUTION
# ============================================================

print("=" * 78)
print("EVALUATION DE LA COMPLETUDE DES METADONNEES")
print("STRUCTURE-AWARE CHUNKING V2.2")
print("=" * 78)

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {INPUT_FILE}")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

records = load_jsonl(INPUT_FILE)

if not records:
    raise ValueError("Le fichier JSONL est vide.")

df = pd.DataFrame(records).reset_index(drop=True)

total = len(df)

print("\nNombre de subchunks charges :", total)

# ============================================================
# 1. COMPLETUDE DES CHAMPS
# ============================================================

all_fields = CORE_FIELDS + OPTIONAL_FIELDS

field_results = []

for field in all_fields:
    exists = field in df.columns

    if exists:
        missing_count = int(df[field].apply(is_missing).sum())
    else:
        missing_count = total

    present_count = total - missing_count

    field_results.append({
        "field": field,
        "required": field in CORE_FIELDS,
        "present": present_count,
        "missing": missing_count,
        "completeness_pct": present_count / total * 100
    })

field_df = pd.DataFrame(field_results)

# ============================================================
# 2. INITIALISATION DES ERREURS
# ============================================================

issues = []

# Vérification des champs indispensables
for field in CORE_FIELDS:
    if field not in df.columns:
        for _, row in df.iterrows():
            add_issue(
                issues, row, field,
                "required_field_missing_from_schema"
            )
        continue

    for _, row in df[df[field].apply(is_missing)].iterrows():
        add_issue(
            issues, row, field,
            "required_value_missing"
        )

# ============================================================
# 3. IDENTIFIANTS
# ============================================================

if "chunk_id" in df.columns:
    valid_ids = df["chunk_id"].dropna().astype(str)

    duplicate_mask = df["chunk_id"].notna() & df["chunk_id"].duplicated(
        keep=False
    )

    for _, row in df[duplicate_mask].iterrows():
        add_issue(
            issues, row, "chunk_id",
            "duplicate_chunk_id",
            row["chunk_id"]
        )

if "parent_chunk_id" in df.columns:
    for _, row in df.iterrows():
        if not is_missing(row.get("parent_chunk_id")):
            if not isinstance(row["parent_chunk_id"], str):
                add_issue(
                    issues, row, "parent_chunk_id",
                    "invalid_identifier_type",
                    row["parent_chunk_id"]
                )

# ============================================================
# 4. CATEGORIES
# ============================================================

if "category" in df.columns:
    for _, row in df.iterrows():
        category = row.get("category")

        if not is_missing(category) and category not in VALID_CATEGORIES:
            add_issue(
                issues, row, "category",
                "unknown_category",
                category
            )

# ============================================================
# 5. TEXTE ET CHAR_COUNT
# ============================================================

if "text" in df.columns and "char_count" in df.columns:
    for _, row in df.iterrows():
        text_value = row.get("text")
        char_count = row.get("char_count")

        if isinstance(text_value, str) and not is_missing(char_count):
            try:
                declared_size = int(char_count)
                actual_size = len(text_value)

                if declared_size != actual_size:
                    add_issue(
                        issues, row, "char_count",
                        "text_length_mismatch",
                        f"declared={declared_size}, actual={actual_size}"
                    )
            except (ValueError, TypeError, OverflowError):
                add_issue(
                    issues, row, "char_count",
                    "invalid_numeric_value",
                    char_count
                )

# ============================================================
# 6. OFFSETS
# ============================================================

offset_columns = ["start_offset", "end_offset"]

for column in offset_columns:
    if column in df.columns:
        for _, row in df.iterrows():
            value = row.get(column)

            try:
                numeric_value = float(value)

                if not np.isfinite(numeric_value) or numeric_value < 0:
                    raise ValueError

                if not numeric_value.is_integer():
                    raise ValueError

            except (ValueError, TypeError, OverflowError):
                add_issue(
                    issues, row, column,
                    "invalid_offset",
                    value
                )

if all(col in df.columns for col in offset_columns):
    if "char_count" in df.columns:
        for _, row in df.iterrows():
            try:
                start = int(row["start_offset"])
                end = int(row["end_offset"])
                size = int(row["char_count"])

                if end <= start:
                    add_issue(
                        issues, row, "end_offset",
                        "end_offset_not_after_start",
                        end
                    )
                elif end - start != size:
                    add_issue(
                        issues, row, "offset_length_mismatch",
                        "offset_difference_does_not_match_char_count",
                        f"offset_length={end-start}, char_count={size}"
                    )

            except (ValueError, TypeError, OverflowError):
                pass

# ============================================================
# 7. PAGES
# ============================================================

if all(col in df.columns for col in ["page_start", "page_end"]):
    for _, row in df.iterrows():
        try:
            page_start = int(row["page_start"])
            page_end = int(row["page_end"])

            if page_start < 1 or page_end < 1:
                add_issue(
                    issues, row, "page",
                    "page_number_below_one",
                    f"{page_start}-{page_end}"
                )
            elif page_end < page_start:
                add_issue(
                    issues, row, "page_end",
                    "page_end_before_page_start",
                    page_end
                )

        except (ValueError, TypeError, OverflowError):
            add_issue(
                issues, row, "page",
                "invalid_page_range"
            )

# ============================================================
# 8. SUBDIVISION METHOD
# ============================================================

if "subdivision_method" in df.columns:
    for _, row in df.iterrows():
        method = row.get("subdivision_method")

        if not is_missing(method) and method not in VALID_METHODS:
            add_issue(
                issues, row, "subdivision_method",
                "unknown_subdivision_method",
                method
            )

# ============================================================
# 9. IS_SUBDIVIDED
# ============================================================

if "is_subdivided" in df.columns:
    for _, row in df.iterrows():
        parsed = parse_bool(row.get("is_subdivided"))

        if parsed is None:
            add_issue(
                issues, row, "is_subdivided",
                "invalid_boolean_value",
                row.get("is_subdivided")
            )

        method = row.get("subdivision_method")

        if parsed is not None:
            if method == "not_split" and parsed:
                add_issue(
                    issues, row, "is_subdivided",
                    "not_split_but_flag_is_true"
                )

            if method == "structural" and not parsed:
                add_issue(
                    issues, row, "is_subdivided",
                    "structural_but_flag_is_false"
                )

# ============================================================
# 10. INDEX ET NOMBRE DE SUBCHUNKS
# ============================================================

if all(
    col in df.columns
    for col in ["subchunk_index", "subchunk_count", "parent_chunk_id"]
):
    for _, row in df.iterrows():
        try:
            index = int(row["subchunk_index"])
            count = int(row["subchunk_count"])

            if count < 1:
                add_issue(
                    issues, row, "subchunk_count",
                    "subchunk_count_below_one",
                    count
                )

            if index < 0 or index >= count:
                # Le format d'indexation peut être 0-based ou 1-based.
                # Le contrôle définitif est effectué par groupe ci-dessous.
                if not (1 <= index <= count):
                    add_issue(
                        issues, row, "subchunk_index",
                        "index_outside_possible_range",
                        f"index={index}, count={count}"
                    )

        except (ValueError, TypeError, OverflowError):
            add_issue(
                issues, row, "subchunk_index",
                "invalid_index_or_count"
            )

    # Vérification de chaque groupe parent
    for parent_id, group in df.groupby("parent_chunk_id", dropna=False):
        try:
            counts = pd.to_numeric(
                group["subchunk_count"], errors="raise"
            ).astype(int)

            indices = pd.to_numeric(
                group["subchunk_index"], errors="raise"
            ).astype(int)

            if counts.nunique() != 1:
                for _, row in group.iterrows():
                    add_issue(
                        issues, row, "subchunk_count",
                        "inconsistent_count_within_parent"
                    )

            declared_count = int(counts.iloc[0])

            if declared_count != len(group):
                for _, row in group.iterrows():
                    add_issue(
                        issues, row, "subchunk_count",
                        "declared_count_differs_from_actual_children",
                        f"declared={declared_count}, actual={len(group)}"
                    )

            if indices.duplicated().any():
                for _, row in group[indices.duplicated(keep=False)].iterrows():
                    add_issue(
                        issues, row, "subchunk_index",
                        "duplicate_index_within_parent"
                    )

            if indices.nunique() == len(group) and declared_count == len(group):
                actual_indices = sorted(indices.tolist())

                zero_based = list(range(declared_count))
                one_based = list(range(1, declared_count + 1))

                if actual_indices not in [zero_based, one_based]:
                    for _, row in group.iterrows():
                        add_issue(
                            issues, row, "subchunk_index",
                            "non_contiguous_indices_within_parent",
                            actual_indices
                        )

        except (ValueError, TypeError, IndexError):
            for _, row in group.iterrows():
                add_issue(
                    issues, row, "subchunk_index",
                    "parent_group_index_validation_failed"
                )

# ============================================================
# 11. COHERENCE METHOD / PARENT
# ============================================================

if all(
    col in df.columns
    for col in ["chunk_id", "parent_chunk_id", "subdivision_method"]
):
    for _, row in df.iterrows():
        if (
            row.get("subdivision_method") == "not_split"
            and not is_missing(row.get("chunk_id"))
            and not is_missing(row.get("parent_chunk_id"))
            and str(row["chunk_id"]) != str(row["parent_chunk_id"])
        ):
            add_issue(
                issues, row, "parent_chunk_id",
                "not_split_chunk_id_differs_from_parent_id"
            )

# ============================================================
# 12. COMPLETUDE PAR CATEGORIE
# ============================================================

category_results = []

for category in EXPECTED_CATEGORIES:
    subset = df[df["category"] == category]

    category_results.append({
        "category": category,
        "count": len(subset),
        "missing_core_values": sum(
            int(subset[col].apply(is_missing).sum())
            for col in CORE_FIELDS
            if col in subset.columns
        )
    })

category_df = pd.DataFrame(category_results)

# ============================================================
# 13. TABLEAU DES ERREURS
# ============================================================

issues_df = pd.DataFrame(
    issues,
    columns=[
        "chunk_id", "source", "category",
        "field", "problem", "value"
    ]
)

# Nombre de chunks avec au moins une erreur
if len(issues_df):
    affected_chunks = issues_df["chunk_id"].nunique()
else:
    affected_chunks = 0

# ============================================================
# 14. EXPORT CSV DETAILLE
# ============================================================

details = df.copy()

details["metadata_missing_core"] = details.apply(
    lambda row: sum(
        is_missing(row.get(field))
        for field in CORE_FIELDS
    ),
    axis=1
)

details["metadata_valid"] = details["metadata_missing_core"] == 0

if len(issues_df):
    error_counts = (
        issues_df.groupby("chunk_id")
        .size()
        .to_dict()
    )
else:
    error_counts = {}

details["validation_error_count"] = (
    details["chunk_id"].map(error_counts).fillna(0).astype(int)
)

details["validation_status"] = np.where(
    details["validation_error_count"] == 0,
    "valid",
    "review"
)

details.to_csv(
    OUTPUT_DETAILS,
    index=False,
    encoding="utf-8-sig"
)

# CSV séparé des anomalies
OUTPUT_ISSUES = REPORT_DIR / "metadata_completeness_issues_v1.csv"

issues_df.to_csv(
    OUTPUT_ISSUES,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# 15. GENERATION DU RAPPORT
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
add("RAPPORT D'EVALUATION DE LA COMPLETUDE DES METADONNEES")
add("STRUCTURE-AWARE CHUNKING V2.2")
add("=" * 78)

section("1. CONFIGURATION")
add(f"Fichier analyse : {INPUT_FILE}")
add(f"Nombre de subchunks : {total}")
add("Source : adaptive_subchunks_v2_2.jsonl")

section("2. COMPLETUDE DES CHAMPS")

add(f"{'Champ':28s} {'Type':12s} {'Presents':>10s} {'Manquants':>10s} {'Taux':>10s}")

for _, row in field_df.iterrows():
    field_type = "obligatoire" if row["required"] else "optionnel"

    add(
        f"{row['field']:28s} "
        f"{field_type:12s} "
        f"{row['present']:10d} "
        f"{row['missing']:10d} "
        f"{row['completeness_pct']:9.2f} %"
    )

section("3. VERIFICATION DES IDENTIFIANTS")

if "chunk_id" in df.columns:
    add(f"Identifiants uniques : {df['chunk_id'].nunique()}")
    add(f"Identifiants dupliques : {int(df['chunk_id'].duplicated().sum())}")

section("4. VALIDATION DU TEXTE ET DES TAILLES")

if "text" in df.columns and "char_count" in df.columns:
    add("Longueur du texte comparee a char_count.")
    add("Les divergences sont repertoriees dans les anomalies.")
else:
    add("Verification impossible : text ou char_count absent.")

section("5. VALIDATION DES OFFSETS ET DES PAGES")

add("Offsets : start_offset et end_offset.")
add("Controle : end_offset - start_offset = char_count.")
add("Pages : page_start et page_end.")
add("Controle : page_start >= 1 et page_end >= page_start.")

section("6. VALIDATION DES SUBDIVISIONS")

if "subdivision_method" in df.columns:
    add("Distribution des methodes :")
    for method, count in df["subdivision_method"].value_counts(dropna=False).items():
        add(f"  {method}: {count} ({count / total * 100:.2f} %)")

add()
add("Verification de is_subdivided et de subdivision_method.")
add("Verification des indices et du nombre de subchunks par parent.")

section("7. RESULTATS PAR CATEGORIE")

for _, row in category_df.iterrows():
    add(
        f"{row['category']}: "
        f"{row['count']} chunks, "
        f"{row['missing_core_values']} valeurs obligatoires manquantes"
    )

section("8. ANOMALIES DETECTEES")

add(f"Nombre total d'anomalies : {len(issues_df)}")
add(f"Chunks concernes : {affected_chunks}")

if len(issues_df):
    for problem, count in issues_df["problem"].value_counts().items():
        add(f"  {problem}: {count}")

    add()
    add("DETAIL DES ANOMALIES (maximum 100 lignes)")

    for _, row in issues_df.head(100).iterrows():
        add(
            f"  {row['chunk_id']} | {row['field']} | "
            f"{row['problem']} | {row['value']}"
        )
else:
    add("Aucune anomalie detectee.")

section("9. SYNTHESE")

required_missing = int(
    field_df[field_df["required"]]["missing"].sum()
)

required_field_count = len(CORE_FIELDS)

required_completeness = (
    1 - required_missing / (total * required_field_count)
) * 100

add(f"Completu​de des champs obligatoires : {required_completeness:.2f} %")
add(f"Valeurs obligatoires manquantes : {required_missing}")
add(f"Anomalies de validation : {len(issues_df)}")
add(f"Chunks affectes : {affected_chunks}")

section("10. CONCLUSION")

if required_missing == 0 and len(issues_df) == 0:
    add("PASS : toutes les verifications effectuees sont satisfaisantes.")
elif required_missing == 0:
    add(
        "ATTENTION : les champs obligatoires sont presents, "
        "mais des incoherences de validation doivent etre examinees."
    )
else:
    add(
        "ECHEC : des champs obligatoires sont absents. "
        "Une correction est necessaire avant l'indexation."
    )

add(
    "Les champs optionnels sont rapportes separement. "
    "Leur absence n'est pas automatiquement consideree comme une erreur."
)

add(
    "Cette evaluation verifie la structure et la coherence des metadonnees. "
    "Elle ne prouve pas a elle seule la validite juridique du contenu."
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
# AFFICHAGE FINAL
# ============================================================

print("\n========== COMPLETUDE DES METADONNEES ==========")

print(
    field_df[
        ["field", "required", "present", "missing", "completeness_pct"]
    ].to_string(index=False)
)

print("\n========== VALIDATION ==========")
print("Anomalies detectees :", len(issues_df))
print("Chunks concernes :", affected_chunks)
print("Valeurs obligatoires manquantes :", required_missing)

print("\n========== FICHIERS CREES ==========")
print("Rapport :", OUTPUT_REPORT)
print("Details :", OUTPUT_DETAILS)
print("Anomalies :", OUTPUT_ISSUES)

print("\nSTATUT :", (
    "PASS"
    if required_missing == 0 and len(issues_df) == 0
    else "VERIFICATION NECESSAIRE"
))
