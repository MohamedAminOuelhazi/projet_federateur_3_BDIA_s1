import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GT_PATH = ROOT / "chunking/structure_aware/reports/cassation_ground_manual_review_v2.csv"
DOC_PATH = ROOT / "chunking/structure_aware/reports/reconstructed_documents_v2.jsonl"
REPORT_DIR = ROOT / "chunking/structure_aware/reports"

PRIMARY_OUT = REPORT_DIR / "ground_boundaries_primary_v2.csv"
RESERVED_OUT = REPORT_DIR / "ground_boundaries_reserved_v2.csv"

def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

print("=" * 85)
print("PREPARATION DES FRONTIERES JURIDIQUES V2")
print("=" * 85)

gt = pd.read_csv(GT_PATH, encoding="utf-8-sig")
documents = load_jsonl(DOC_PATH)

doc_index = {doc["source"]: doc for doc in documents}

primary_labels = {"individual_ground", "grouped_ground"}

primary = []
reserved = []
errors = []

for _, row in gt.iterrows():
    label = row["manual_label"]
    review = row["semantic_review"]

    # Les réponses aux moyens ne créent pas de nouvelle frontière.
    if label == "ground_response":
        continue

    if label not in primary_labels:
        continue

    if review not in {"confirmed", "confirmed_with_reservation"}:
        continue

    source = row["source"]
    page = int(row["page"])
    local_start = int(row["start_offset"])
    local_end = int(row["end_offset"])
    marker = str(row["matched_text"])

    doc = doc_index.get(source)
    if doc is None:
        errors.append((row["occurrence_id"], "source_missing"))
        continue

    span = next(
        (s for s in doc["page_spans"] if int(s["page"]) == page),
        None
    )

    if span is None:
        errors.append((row["occurrence_id"], "page_missing"))
        continue

    page_start = int(span["start_offset"])
    page_end = int(span["end_offset"])

    if local_start < 0 or local_end < local_start:
        errors.append((row["occurrence_id"], "invalid_local_offsets"))
        continue

    # Vérification de la position dans la page reconstruite.
    page_text = doc["text"][page_start:page_end]

    if page_text[local_start:local_end] != marker:
        errors.append((row["occurrence_id"], "local_text_mismatch"))
        continue

    global_start = page_start + local_start
    global_end = page_start + local_end

    # Vérification de la position dans le document reconstruit.
    if doc["text"][global_start:global_end] != marker:
        errors.append((row["occurrence_id"], "global_text_mismatch"))
        continue

    record = {
        "boundary_id": row["occurrence_id"],
        "source": source,
        "page": page,
        "local_start_offset": local_start,
        "local_end_offset": local_end,
        "global_start_offset": global_start,
        "global_end_offset": global_end,
        "matched_text": marker,
        "final_label": label,
        "semantic_review": review,
        "evaluation_role": (
            "primary"
            if review == "confirmed"
            else "sensitivity"
        ),
        "boundary_action": "create_boundary",
        "position_status": "exact_match"
    }

    if review == "confirmed":
        primary.append(record)
    else:
        reserved.append(record)

primary_df = pd.DataFrame(primary)
reserved_df = pd.DataFrame(reserved)

if errors:
    print("\nERREURS DE VALIDATION :")
    for error in errors[:30]:
        print(error)

    raise SystemExit(
        f"\nPreparation arretee : {len(errors)} erreur(s). "
        "Aucun fichier de sortie n'a ete enregistre."
    )

# Contrôles supplémentaires avant sauvegarde.
if primary_df["boundary_id"].duplicated().any():
    raise SystemExit("IDs dupliques dans l'ensemble principal.")

if reserved_df["boundary_id"].duplicated().any():
    raise SystemExit("IDs dupliques dans l'ensemble secondaire.")

primary_df.to_csv(PRIMARY_OUT, index=False, encoding="utf-8-sig")
reserved_df.to_csv(RESERVED_OUT, index=False, encoding="utf-8-sig")

print("\nENSEMBLE PRINCIPAL")
print("Frontieres :", len(primary_df))
print(primary_df["final_label"].value_counts().to_string())

print("\nENSEMBLE SECONDAIRE")
print("Frontieres :", len(reserved_df))
print(reserved_df["final_label"].value_counts().to_string())

print("\nVERIFICATIONS")
print("Erreurs :", len(errors))
print("Total prepare :", len(primary_df) + len(reserved_df))

print("\nFICHIERS CREES")
print(PRIMARY_OUT)
print(RESERVED_OUT)

print("\nPREPARATION TERMINEE.")
