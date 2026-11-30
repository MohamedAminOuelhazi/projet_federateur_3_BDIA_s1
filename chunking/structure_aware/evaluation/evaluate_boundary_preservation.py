import json
import csv
from pathlib import Path
from collections import defaultdict, Counter

BASE = Path("chunking/structure_aware/reports")
OUT = Path("chunking/structure_aware/evaluation/reports")

OUT.mkdir(parents=True, exist_ok=True)

BOUNDARY_FILE = BASE / "ground_boundaries_primary_v2.csv"
CHUNK_FILE = BASE / "structure_aware_chunks_v2_2.jsonl"
SUBCHUNK_FILE = BASE / "adaptive_subchunks_v2_2.jsonl"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_int(value):
    return int(value)


print("=" * 75)
print("CHUNKING EVALUATION V1 - BOUNDARY PRESERVATION")
print("=" * 75)

boundaries = load_csv(BOUNDARY_FILE)
chunks = load_jsonl(CHUNK_FILE)
subchunks = load_jsonl(SUBCHUNK_FILE)

print("\nDONNEES CHARGEES")
print("Frontieres :", len(boundaries))
print("Chunks initiaux :", len(chunks))
print("Sous-chunks :", len(subchunks))

# --------------------------------------------------
# 1. Indexation des chunks par boundary_id
# --------------------------------------------------

chunks_by_boundary = defaultdict(list)

for chunk in chunks:
    bid = chunk.get("boundary_id")
    if bid:
        chunks_by_boundary[bid].append(chunk)

# --------------------------------------------------
# 2. Indexation des sous-chunks par parent
# --------------------------------------------------

subchunks_by_parent = defaultdict(list)

for sub in subchunks:
    parent_id = sub.get("parent_chunk_id")
    if parent_id:
        subchunks_by_parent[parent_id].append(sub)

# --------------------------------------------------
# 3. Evaluation des frontieres
# --------------------------------------------------

results = []

checks = Counter()
errors = []

for boundary in boundaries:

    bid = boundary["boundary_id"]
    source = boundary["source"]

    expected_start = to_int(boundary["global_start_offset"])
    expected_label = boundary["final_label"]
    matched_text = boundary["matched_text"]

    matches = chunks_by_boundary.get(bid, [])

    row = {
        "boundary_id": bid,
        "source": source,
        "expected_label": expected_label,
        "expected_start": expected_start,
        "chunk_found": False,
        "unique_chunk": False,
        "source_match": False,
        "offset_match": False,
        "category_match": False,
        "text_match": False,
        "parent_found": False,
        "child_start_match": False,
        "child_end_match": False,
        "child_continuity": False,
        "child_category_match": False,
        "status": "ERROR"
    }

    issues = []

    # A. Correspondance frontière / chunk

    if len(matches) == 0:
        issues.append("missing_chunk")
    else:
        row["chunk_found"] = True
        checks["boundary_found"] += 1

    if len(matches) == 1:
        row["unique_chunk"] = True
        checks["unique_boundary"] += 1
    else:
        issues.append("duplicate_or_ambiguous_chunk")

    if len(matches) == 1:

        chunk = matches[0]
        parent_id = chunk["chunk_id"]

        # B. Source

        if chunk.get("source") == source:
            row["source_match"] = True
            checks["source_match"] += 1
        else:
            issues.append("source_mismatch")

        # C. Offset

        if to_int(chunk["start_offset"]) == expected_start:
            row["offset_match"] = True
            checks["offset_match"] += 1
        else:
            issues.append("offset_mismatch")

        # D. Catégorie

        if chunk.get("category") == expected_label:
            row["category_match"] = True
            checks["category_match"] += 1
        else:
            issues.append("category_mismatch")

        # E. Texte

        if chunk.get("text", "").startswith(matched_text):
            row["text_match"] = True
            checks["text_match"] += 1
        else:
            issues.append("matched_text_not_at_chunk_start")

        # --------------------------------------------------
        # 4. Evaluation parent / enfants
        # --------------------------------------------------

        children = subchunks_by_parent.get(parent_id, [])

        if not children:
            issues.append("missing_children")
        else:

            row["parent_found"] = True
            checks["parent_found"] += 1

            children = sorted(
                children,
                key=lambda x: (
                    to_int(x["start_offset"]),
                    to_int(x.get("subchunk_index", 0))
                )
            )

            parent_start = to_int(chunk["start_offset"])
            parent_end = to_int(chunk["end_offset"])

            first = children[0]
            last = children[-1]

            if to_int(first["start_offset"]) == parent_start:
                row["child_start_match"] = True
                checks["child_start_match"] += 1
            else:
                issues.append("child_start_mismatch")

            if to_int(last["end_offset"]) == parent_end:
                row["child_end_match"] = True
                checks["child_end_match"] += 1
            else:
                issues.append("child_end_mismatch")

            # Vérification des trous et chevauchements

            continuous = True

            for previous, current in zip(children, children[1:]):

                if to_int(previous["end_offset"]) != to_int(current["start_offset"]):
                    continuous = False
                    break

            if continuous:
                row["child_continuity"] = True
                checks["child_continuity"] += 1
            else:
                issues.append("child_gap_or_overlap")

            # Cohérence de catégorie

            if all(
                child.get("category") == expected_label
                for child in children
            ):
                row["child_category_match"] = True
                checks["child_category_match"] += 1
            else:
                issues.append("child_category_mismatch")

    row["status"] = "PASS" if not issues else "ERROR"
    row["issues"] = ";".join(issues)

    if issues:
        errors.append({
            "boundary_id": bid,
            "issues": issues
        })

    results.append(row)


# --------------------------------------------------
# 5. Calcul des métriques
# --------------------------------------------------

total = len(boundaries)
passed = sum(r["status"] == "PASS" for r in results)
failed = total - passed

coverage = (
    checks["boundary_found"] / total * 100
    if total else 0
)

exact_offset = (
    checks["offset_match"] / total * 100
    if total else 0
)

category_accuracy = (
    checks["category_match"] / total * 100
    if total else 0
)

text_accuracy = (
    checks["text_match"] / total * 100
    if total else 0
)

# --------------------------------------------------
# 6. Export CSV
# --------------------------------------------------

csv_path = OUT / "boundary_preservation_details_v1.csv"

fieldnames = list(results[0].keys())

with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

# --------------------------------------------------
# 7. Export rapport
# --------------------------------------------------

report_path = OUT / "boundary_preservation_report_v1.txt"

lines = [
    "CHUNKING EVALUATION V1",
    "BOUNDARY PRESERVATION",
    "=" * 70,
    "",
    "DONNEES",
    f"Frontieres principales : {total}",
    f"Chunks initiaux : {len(chunks)}",
    f"Sous-chunks : {len(subchunks)}",
    "",
    "RESULTATS FRONTIERES",
    f"Frontieres retrouvees : {checks['boundary_found']}/{total}",
    f"Chunks uniques : {checks['unique_boundary']}/{total}",
    f"Sources correctes : {checks['source_match']}/{total}",
    f"Offsets exacts : {checks['offset_match']}/{total}",
    f"Categories correctes : {checks['category_match']}/{total}",
    f"Textes correctement positionnes : {checks['text_match']}/{total}",
    "",
    "METRIQUES",
    f"Boundary coverage : {coverage:.2f}%",
    f"Exact offset rate : {exact_offset:.2f}%",
    f"Category accuracy : {category_accuracy:.2f}%",
    f"Text start accuracy : {text_accuracy:.2f}%",
    "",
    "RESULTATS PARENT-ENFANTS",
    f"Parents retrouves : {checks['parent_found']}/{total}",
    f"Debuts enfants corrects : {checks['child_start_match']}/{total}",
    f"Fins enfants correctes : {checks['child_end_match']}/{total}",
    f"Continuite enfants : {checks['child_continuity']}/{total}",
    f"Categories enfants correctes : {checks['child_category_match']}/{total}",
    "",
    "BILAN",
    f"Frontieres PASS : {passed}",
    f"Frontieres ERROR : {failed}",
    "",
    "DETAIL DES ERREURS"
]

if errors:
    for error in errors:
        lines.append(
            f"{error['boundary_id']} : {', '.join(error['issues'])}"
        )
else:
    lines.append("Aucune erreur detectee.")

lines.extend([
    "",
    "NOTE METHODOLOGIQUE",
    "Les frontieres utilisees pour construire les chunks sont le Ground Truth.",
    "Ce test mesure la conformite de l'implementation aux annotations.",
    "Il ne constitue pas une evaluation independante de la qualite juridique.",
])

with open(report_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# --------------------------------------------------
# 8. Affichage
# --------------------------------------------------

print("\nRESULTATS")
print("-" * 70)
print(f"Boundary coverage       : {coverage:.2f}%")
print(f"Exact offset rate       : {exact_offset:.2f}%")
print(f"Category accuracy       : {category_accuracy:.2f}%")
print(f"Text start accuracy     : {text_accuracy:.2f}%")

print("\nPARENT / CHILD")
print("Parents retrouves :", checks["parent_found"], "/", total)
print("Debuts enfants corrects :", checks["child_start_match"], "/", total)
print("Fins enfants correctes :", checks["child_end_match"], "/", total)
print("Continuite :", checks["child_continuity"], "/", total)
print("Categories enfants :", checks["child_category_match"], "/", total)

print("\nBILAN")
print("PASS :", passed)
print("ERROR :", failed)

print("\nRAPPORTS")
print(report_path)
print(csv_path)

print("\n" + "=" * 75)
