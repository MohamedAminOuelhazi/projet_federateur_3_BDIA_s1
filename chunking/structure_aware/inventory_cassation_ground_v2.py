
import json
import csv
import re
from pathlib import Path

INPUT = Path("extraction/extracted_v2.jsonl")

OUTPUT = Path(
    "chunking/structure_aware/reports/"
    "cassation_ground_occurrences_v2.csv"
)

PATTERN = re.compile(r"عن\s*المطعن")

def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    occurrences = []

    with INPUT.open("r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)

            source = record.get("source", "")
            page = record.get("page", "")
            text = record.get("text", "")

            for index, match in enumerate(PATTERN.finditer(text), 1):
                start = match.start()
                end = match.end()

                context_start = max(0, start - 180)
                context_end = min(len(text), end + 350)

                occurrences.append({
                    "source": source,
                    "page": page,
                    "occurrence_in_page": index,
                    "start_offset": start,
                    "end_offset": end,
                    "matched_text": match.group(),
                    "context_before": text[context_start:start],
                    "context_after": text[end:context_end],
                })

    fields = [
        "source",
        "page",
        "occurrence_in_page",
        "start_offset",
        "end_offset",
        "matched_text",
        "context_before",
        "context_after",
    ]

    with OUTPUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(occurrences)

    print("\n========== INVENTAIRE DES MOYENS V2 ==========")
    print("Occurrences détectées :", len(occurrences))
    print("Documents concernés :", len(set(r["source"] for r in occurrences)))
    print("Pages concernées :", len(set((r["source"], r["page"]) for r in occurrences)))
    print("Rapport créé :", OUTPUT)

if __name__ == "__main__":
    main()
