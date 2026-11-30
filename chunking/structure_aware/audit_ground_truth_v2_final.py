import pandas as pd
from pathlib import Path

REPORTS = Path("chunking/structure_aware/reports")

GT = REPORTS / "cassation_ground_manual_review_v2.csv"
LOG = REPORTS / "ground_truth_corrections_v2.csv"

EXPECTED_LABELS = {
    "individual_ground": 92,
    "grouped_ground": 45,
    "ground_response": 23,
    "not_a_boundary": 0,
    "uncertain_ground": 0,
}

EXPECTED_STATUSES = {
    "confirmed": 132,
    "confirmed_with_reservation": 12,
    "rejected": 16,
}

EXPECTED_CORRECTIONS = {
    "GV2_0057": ("grouped_ground", "ground_response"),
    "GV2_0028": ("individual_ground", "ground_response"),
    "GV2_0029": ("individual_ground", "ground_response"),
    "GV2_0041": ("individual_ground", "ground_response"),
    "GV2_0078": ("individual_ground", "ground_response"),
    "GV2_0058": ("individual_ground", "ground_response"),
    "GV2_0069": ("individual_ground", "ground_response"),
    "GV2_0070": ("individual_ground", "ground_response"),
    "GV2_0097": ("individual_ground", "ground_response"),
    "GV2_0150": ("individual_ground", "ground_response"),
    "GV2_0151": ("individual_ground", "ground_response"),
    "GV2_0153": ("individual_ground", "ground_response"),
    "GV2_0154": ("individual_ground", "ground_response"),
    "GV2_0155": ("individual_ground", "ground_response"),
    "GV2_0159": ("individual_ground", "ground_response"),
    "GV2_0160": ("individual_ground", "ground_response"),
}

errors = []

def check(condition, message):
    if condition:
        print("[OK]", message)
    else:
        print("[ERREUR]", message)
        errors.append(message)

# ==========================================================
# 1. Lecture des fichiers
# ==========================================================

df = pd.read_csv(GT, encoding="utf-8-sig")
log = pd.read_csv(LOG, encoding="utf-8-sig")

print("\n========== AUDIT GLOBAL GROUND TRUTH V2 ==========")

print("\nDimensions :")
print("Ground Truth :", df.shape)
print("Journal :", log.shape)

# ==========================================================
# 2. Intégrité structurelle
# ==========================================================

check(
    len(df) == 160,
    "Le Ground Truth contient exactement 160 occurrences."
)

check(
    "occurrence_id" in df.columns,
    "Colonne occurrence_id présente."
)

check(
    df["occurrence_id"].notna().all(),
    "Aucun identifiant vide."
)

check(
    not df["occurrence_id"].duplicated().any(),
    "Aucun identifiant dupliqué."
)

expected_ids = {f"GV2_{i:04d}" for i in range(1, 161)}
actual_ids = set(df["occurrence_id"].dropna().astype(str))

check(
    actual_ids == expected_ids,
    "Les identifiants GV2_0001 à GV2_0160 sont tous présents."
)

# ==========================================================
# 3. Répartition finale des étiquettes
# ==========================================================

print("\n========== REPARTITION DES LABELS ==========")

label_counts = df["manual_label"].value_counts(dropna=False)

print(label_counts.to_string())

for label, expected in EXPECTED_LABELS.items():
    actual = int((df["manual_label"] == label).sum())
    check(
        actual == expected,
        f"{label}: {actual}, attendu {expected}."
    )

check(
    df["manual_label"].notna().all(),
    "Aucune étiquette manuelle vide."
)

# ==========================================================
# 4. Validation sémantique
# ==========================================================

print("\n========== STATUTS SEMANTIQUES ==========")

status_counts = df["semantic_review"].value_counts(dropna=False)

print(status_counts.to_string())

for status, expected in EXPECTED_STATUSES.items():
    actual = int((df["semantic_review"] == status).sum())
    check(
        actual == expected,
        f"{status}: {actual}, attendu {expected}."
    )

check(
    df["semantic_review"].notna().all(),
    "Aucun statut sémantique vide."
)

valid_statuses = set(EXPECTED_STATUSES)

unexpected_statuses = (
    set(df["semantic_review"].dropna().astype(str))
    - valid_statuses
)

check(
    not unexpected_statuses,
    f"Aucun statut sémantique inattendu : {unexpected_statuses}."
)

# ==========================================================
# 5. Cohérence label / statut
# ==========================================================

print("\n========== COHERENCE LABEL / STATUT ==========")

cross = pd.crosstab(
    df["manual_label"],
    df["semantic_review"],
    dropna=False
)

print(cross.to_string())

expected_pairs = {
    ("individual_ground", "confirmed"): 84,
    ("individual_ground", "confirmed_with_reservation"): 8,
    ("grouped_ground", "confirmed"): 41,
    ("grouped_ground", "confirmed_with_reservation"): 4,
    ("ground_response", "confirmed"): 7,
    ("ground_response", "rejected"): 16,
}

for (label, status), expected in expected_pairs.items():
    actual = len(
        df[
            (df["manual_label"] == label)
            & (df["semantic_review"] == status)
        ]
    )

    check(
        actual == expected,
        f"{label} / {status}: {actual}, attendu {expected}."
    )

# ==========================================================
# 6. Contrôle des contextes et commentaires
# ==========================================================

required_context = [
    "source",
    "page",
    "matched_text",
    "context_before",
    "context_after",
]

for col in required_context:
    if col not in df.columns:
        check(False, f"Colonne manquante : {col}.")
    else:
        check(
            df[col].notna().all(),
            f"Aucune valeur vide dans {col}."
        )

check(
    df["review_comment"].notna().all(),
    "Tous les commentaires de validation sont renseignés."
)

# ==========================================================
# 7. Cohérence du journal des corrections
# ==========================================================

print("\n========== AUDIT DU JOURNAL ==========")

normalized = {
    str(c).strip().lower(): c for c in log.columns
}

def find_column(candidates):
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None

col_id = find_column(["occurrence_id", "id"])
col_old = find_column([
    "old_label", "old_manual_label",
    "ancienne_label", "ancienne_etiquette"
])
col_new = find_column([
    "new_label", "new_manual_label",
    "nouvelle_label", "nouvelle_etiquette"
])

if not all([col_id, col_old, col_new]):
    check(False, "Colonnes du journal identifiables.")
else:
    check(True, "Colonnes du journal identifiables.")

    check(
        len(log) == 16,
        f"Le journal contient 16 corrections (actuel : {len(log)})."
    )

    check(
        log[col_id].notna().all(),
        "Aucun identifiant vide dans le journal."
    )

    check(
        not log[col_id].astype(str).duplicated().any(),
        "Aucun identifiant dupliqué dans le journal."
    )

    logged_ids = set(log[col_id].astype(str))

    check(
        logged_ids == set(EXPECTED_CORRECTIONS),
        "Les 16 identifiants corrigés correspondent au journal attendu."
    )

    for oid, (old_label, new_label) in EXPECTED_CORRECTIONS.items():
        rows = log[log[col_id].astype(str) == oid]

        if len(rows) != 1:
            check(False, f"{oid}: une seule correction dans le journal.")
            continue

        entry = rows.iloc[0]

        check(
            entry[col_old] == old_label,
            f"{oid}: ancienne étiquette correcte."
        )

        check(
            entry[col_new] == new_label,
            f"{oid}: nouvelle étiquette correcte."
        )

        current = df[df["occurrence_id"] == oid]

        check(
            len(current) == 1
            and current.iloc[0]["manual_label"] == new_label,
            f"{oid}: étiquette finale cohérente avec le journal."
        )

# ==========================================================
# 8. Résultat final
# ==========================================================

print("\n========== RESULTAT FINAL ==========")

if not errors:
    print("AUDIT GLOBAL : REUSSI")
    print("160 occurrences contrôlées.")
    print("Aucune anomalie détectée.")
else:
    print("AUDIT GLOBAL : ECHEC")
    print("Nombre d'anomalies :", len(errors))

    for error in errors:
        print("-", error)

print("\nAucun fichier n'a été modifié.")
