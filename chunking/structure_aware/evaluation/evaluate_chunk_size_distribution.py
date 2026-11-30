from pathlib import Path
import json
import pandas as pd
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[3]

REPORT_DIR = (
    ROOT
    / "chunking"
    / "structure_aware"
    / "evaluation"
    / "reports"
)

INPUT_FILE = (
    ROOT
    / "chunking"
    / "structure_aware"
    / "reports"
    / "adaptive_subchunks_v2_2.jsonl"
)

OUTPUT_CSV = REPORT_DIR / "chunk_size_distribution_details_v1.csv"
OUTPUT_REPORT = REPORT_DIR / "chunk_size_distribution_report_v1.txt"

TARGET = 4500
MIN_SIZE = 3000
MAX_SIZE = 6000

THRESHOLDS = [1000, 2000, 3000, 4500, 6000, 8000, 10000]

# ============================================================
# UTILITAIRES
# ============================================================

def load_jsonl(path):
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(
                    f"Erreur JSON ligne {line_number}: {e}"
                )

    return records


def format_number(value):
    return f"{value:,.2f}".replace(",", " ")


def section(title):
    return [
        "",
        "=" * 78,
        title,
        "=" * 78
    ]


# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 78)
print("EVALUATION DE LA DISTRIBUTION DES TAILLES")
print("STRUCTURE-AWARE CHUNKING V2.2")
print("=" * 78)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {INPUT_FILE}"
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)

records = load_jsonl(INPUT_FILE)

if not records:
    raise ValueError("Le fichier JSONL est vide.")

df = pd.DataFrame(records)

# ============================================================
# VERIFICATION DES COLONNES
# ============================================================

print("\nNombre de subchunks charges :", len(df))

if "char_count" not in df.columns:
    if "text" in df.columns:
        df["char_count"] = df["text"].astype(str).str.len()
    else:
        raise ValueError(
            "Aucune colonne char_count ou text disponible."
        )

if "category" not in df.columns:
    raise ValueError("Colonne category absente.")

df["char_count"] = pd.to_numeric(
    df["char_count"],
    errors="coerce"
)

if df["char_count"].isna().any():
    raise ValueError("Certaines tailles sont invalides.")

if (df["char_count"] < 0).any():
    raise ValueError("Une taille negative a ete detectee.")

if "chunk_id" not in df.columns:
    raise ValueError("Colonne chunk_id absente.")

if df["chunk_id"].duplicated().any():
    raise ValueError("Des chunk_id sont dupliques.")

# ============================================================
# STATISTIQUES GLOBALES
# ============================================================

sizes = df["char_count"]

total = len(df)

stats = {
    "count": total,
    "min": sizes.min(),
    "max": sizes.max(),
    "mean": sizes.mean(),
    "median": sizes.median(),
    "std": sizes.std(),
    "q25": sizes.quantile(0.25),
    "q75": sizes.quantile(0.75),
    "q90": sizes.quantile(0.90),
    "q95": sizes.quantile(0.95)
}

# ============================================================
# CLASSES DE TAILLE
# ============================================================

def classify_size(size):
    if size < 1000:
        return "< 1000"
    elif size < 2000:
        return "1000-1999"
    elif size < 3000:
        return "2000-2999"
    elif size <= 4500:
        return "3000-4500"
    elif size <= 6000:
        return "4501-6000"
    elif size <= 8000:
        return "6001-8000"
    elif size <= 10000:
        return "8001-10000"
    else:
        return "> 10000"


df["size_class"] = df["char_count"].apply(classify_size)

class_order = [
    "< 1000",
    "1000-1999",
    "2000-2999",
    "3000-4500",
    "4501-6000",
    "6001-8000",
    "8001-10000",
    "> 10000"
]

class_counts = (
    df["size_class"]
    .value_counts()
    .reindex(class_order, fill_value=0)
)

# ============================================================
# RESPECT DES SEUILS
# ============================================================

threshold_results = {}

for threshold in THRESHOLDS:
    count = int((sizes > threshold).sum())

    threshold_results[threshold] = {
        "count": count,
        "percentage": count / total * 100
    }

# ============================================================
# DISTRIBUTION PAR CATEGORIE
# ============================================================

category_stats = (
    df.groupby("category")["char_count"]
    .agg(
        count="count",
        minimum="min",
        maximum="max",
        mean="mean",
        median="median",
        std="std"
    )
)

category_stats["below_3000"] = (
    df.assign(flag=df["char_count"] < MIN_SIZE)
    .groupby("category")["flag"]
    .sum()
)

category_stats["within_3000_6000"] = (
    df.assign(
        flag=df["char_count"].between(
            MIN_SIZE, MAX_SIZE, inclusive="both"
        )
    )
    .groupby("category")["flag"]
    .sum()
)

category_stats["above_6000"] = (
    df.assign(flag=df["char_count"] > MAX_SIZE)
    .groupby("category")["flag"]
    .sum()
)

# ============================================================
# METHODES DE SUBDIVISION
# ============================================================

if "subdivision_method" in df.columns:
    method_counts = (
        df["subdivision_method"]
        .fillna("unknown")
        .value_counts()
    )
else:
    method_counts = pd.Series(dtype=int)

# ============================================================
# ANALYSE DES DEPASSEMENTS
# ============================================================

oversized = df[df["char_count"] > MAX_SIZE].copy()

oversized_columns = [
    col for col in [
        "chunk_id",
        "parent_chunk_id",
        "source",
        "category",
        "char_count",
        "subdivision_method",
        "is_subdivided",
        "subdivision_quality"
    ]
    if col in oversized.columns
]

oversized = oversized[oversized_columns].sort_values(
    "char_count",
    ascending=False
)

# ============================================================
# ANALYSE DES CHUNKS TRES COURTS
# ============================================================

very_short = df[df["char_count"] < 1000].copy()

short_columns = [
    col for col in [
        "chunk_id",
        "parent_chunk_id",
        "source",
        "category",
        "char_count",
        "subdivision_method"
    ]
    if col in very_short.columns
]

very_short = very_short[short_columns].sort_values(
    "char_count"
)

# ============================================================
# VALIDATION DES PARAMETRES
# ============================================================

within_range = sizes.between(
    MIN_SIZE,
    MAX_SIZE,
    inclusive="both"
).sum()

below_min = (sizes < MIN_SIZE).sum()
above_max = (sizes > MAX_SIZE).sum()

# Les chunks juridiques proteges peuvent depasser le maximum.
protected_oversized = oversized[
    oversized["category"].isin(
        ["individual_ground", "grouped_ground"]
    )
] if "category" in oversized.columns else pd.DataFrame()

# ============================================================
# GENERATION DU RAPPORT
# ============================================================

lines = []

def add(*texts):
    for text in texts:
        lines.append(str(text))


add("=" * 78)
add("RAPPORT D'EVALUATION DE LA DISTRIBUTION DES TAILLES")
add("STRUCTURE-AWARE CHUNKING V2.2")
add("=" * 78)

add(*section("1. CONFIGURATION"))
add(f"Fichier analyse : {INPUT_FILE}")
add(f"Nombre de subchunks : {total}")
add(f"Target size : {TARGET} caracteres")
add(f"Minimum configure : {MIN_SIZE} caracteres")
add(f"Maximum configure : {MAX_SIZE} caracteres")
add("Overlap configure : 0")

add(*section("2. STATISTIQUES GLOBALES"))

for key, value in stats.items():
    if key == "count":
        add(f"{key:15s}: {int(value)}")
    else:
        add(f"{key:15s}: {format_number(value)}")

add(*section("3. DISTRIBUTION PAR CLASSE"))

for class_name, count in class_counts.items():
    percentage = count / total * 100

    add(
        f"{class_name:15s}: "
        f"{int(count):4d} ({percentage:6.2f} %)"
    )

add(*section("4. ANALYSE DES SEUILS"))

for threshold, result in threshold_results.items():
    add(
        f"Chunks > {threshold:5d} caracteres : "
        f"{result['count']:4d} "
        f"({result['percentage']:.2f} %)"
    )

add(*section("5. DISTRIBUTION PAR CATEGORIE"))

for category, row in category_stats.iterrows():
    add()
    add(f"Categorie : {category}")
    add(f"  Nombre : {int(row['count'])}")
    add(f"  Minimum : {format_number(row['minimum'])}")
    add(f"  Maximum : {format_number(row['maximum'])}")
    add(f"  Moyenne : {format_number(row['mean'])}")
    add(f"  Mediane : {format_number(row['median'])}")
    add(f"  Ecart-type : {format_number(row['std'])}")
    add(f"  Inferieur a 3000 : {int(row['below_3000'])}")
    add(f"  Entre 3000 et 6000 : {int(row['within_3000_6000'])}")
    add(f"  Superieur a 6000 : {int(row['above_6000'])}")

add(*section("6. METHODES DE SUBDIVISION"))

if len(method_counts):
    for method, count in method_counts.items():
        add(
            f"{method}: {int(count)} "
            f"({count / total * 100:.2f} %)"
        )
else:
    add("Colonne subdivision_method indisponible.")

add(*section("7. CHUNKS DEPASSANT 6000 CARACTERES"))

add(f"Nombre total : {len(oversized)}")

if len(oversized):
    for _, row in oversized.iterrows():
        add()
        for column, value in row.items():
            add(f"  {column}: {value}")
else:
    add("Aucun depassement.")

add(*section("8. CHUNKS TRES COURTS (< 1000 CARACTERES)"))

add(f"Nombre total : {len(very_short)}")

if len(very_short):
    for _, row in very_short.iterrows():
        add()
        for column, value in row.items():
            add(f"  {column}: {value}")
else:
    add("Aucun chunk tres court.")

add(*section("9. SYNTHESE DES SEUILS"))

add(f"Chunks inferieurs a {MIN_SIZE} : {int(below_min)}")
add(f"Chunks entre {MIN_SIZE} et {MAX_SIZE} : {int(within_range)}")
add(f"Chunks superieurs a {MAX_SIZE} : {int(above_max)}")
add(
    f"Depassements dans les legal grounds proteges : "
    f"{len(protected_oversized)}"
)

add()
add(
    "Attention : le seuil de 6000 caracteres est un objectif "
    "de controle, pas une preuve automatique de mauvaise qualite."
)
add(
    "Les legal grounds proteges ne sont pas necessairement subdivises, "
    "car leur unite juridique doit etre preservee."
)

add(*section("10. CONCLUSION"))

add(
    f"Le dataset contient {total} subchunks. "
    f"La taille moyenne est de {format_number(stats['mean'])} caracteres "
    f"et la mediane est de {format_number(stats['median'])} caracteres."
)

add(
    f"{int(within_range)} chunks ({within_range / total * 100:.2f} %) "
    f"sont compris entre 3000 et 6000 caracteres."
)

add(
    f"{int(above_max)} chunks depassent 6000 caracteres. "
    "Ils doivent etre examines selon leur categorie et leur role juridique."
)

add(
    "Aucune modification des parametres du chunker ne doit etre "
    "effectuee avant l'analyse des depassements et des chunks courts."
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
# EXPORT DES DETAILS CSV
# ============================================================

df.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig"
)

# ============================================================
# AFFICHAGE FINAL
# ============================================================

print("\n========== STATISTIQUES GLOBALES ==========")

print("Nombre de subchunks :", total)
print("Minimum :", stats["min"])
print("Maximum :", stats["max"])
print("Moyenne :", round(stats["mean"], 2))
print("Mediane :", round(stats["median"], 2))

print("\n========== CONTROLE DES SEUILS ==========")

print("Inferieurs a 3000 :", below_min)
print("Entre 3000 et 6000 :", within_range)
print("Superieurs a 6000 :", above_max)

print("\n========== DEPASSEMENTS ==========")

print("Chunks > 6000 :", len(oversized))
print("Legal grounds proteges > 6000 :", len(protected_oversized))

print("\n========== FICHIERS CREES ==========")

print("Rapport :", OUTPUT_REPORT)
print("Details CSV :", OUTPUT_CSV)

print("\nSTATUT : EVALUATION TERMINEE")
