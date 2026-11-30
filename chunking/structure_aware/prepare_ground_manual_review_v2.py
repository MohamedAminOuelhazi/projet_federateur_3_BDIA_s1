import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"

INPUT_CSV = REPORT_DIR / "cassation_ground_occurrences_v2.csv"
OUTPUT_CSV = REPORT_DIR / "cassation_ground_manual_review_v2.csv"

ALLOWED_LABELS = [
    "ground_response",
    "grouped_ground",
    "individual_ground",
    "not_a_boundary",
    "uncertain_ground",
]

def main():

    if not INPUT_CSV.exists():
        raise FileNotFoundError(INPUT_CSV)

    with INPUT_CSV.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise ValueError("Aucune occurrence à annoter.")

    output_rows = []

    for index, row in enumerate(rows, start=1):

        new_row = row.copy()

        new_row["occurrence_id"] = f"GV2_{index:04d}"
        new_row["manual_label"] = ""
        new_row["manual_comment"] = ""

        output_rows.append(new_row)

    fields = list(output_rows[0].keys())

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print("\n========== PREPARATION ANNOTATION V2 ==========")
    print(f"Occurrences à annoter : {len(output_rows)}")
    print(f"Fichier créé : {OUTPUT_CSV}")

    print("\nLabels autorisés :")

    for label in ALLOWED_LABELS:
        print(f"- {label}")


if __name__ == "__main__":
    main()
