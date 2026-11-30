import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]

EXTRACTION = ROOT / "extraction" / "extracted_v2.jsonl"
RECONSTRUCTION = (
    ROOT / "chunking" / "structure_aware" /
    "reports" / "reconstructed_documents_v2.jsonl"
)

def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

print("=" * 85)
print("AUDIT D'INTEGRITE DE LA RECONSTRUCTION V2")
print("=" * 85)

pages = load_jsonl(EXTRACTION)
documents = load_jsonl(RECONSTRUCTION)

page_index = {
    (row["source"], int(row["page"])): row["text"]
    for row in pages
}

results = Counter()
errors = []

for doc in documents:
    source = doc["source"]
    text = doc["text"]
    spans = doc["page_spans"]

    if len(spans) != doc["page_count"]:
        results["page_count_mismatch"] += 1
        errors.append((source, "page_count_mismatch"))

    if len(text) != doc["char_count"]:
        results["char_count_mismatch"] += 1
        errors.append((source, "char_count_mismatch"))

    for i, span in enumerate(spans):
        page = int(span["page"])
        start = int(span["start_offset"])
        end = int(span["end_offset"])

        original = page_index.get((source, page))

        if original is None:
            results["page_missing_in_extraction"] += 1
            errors.append((source, page, "page_missing"))
            continue

        reconstructed_page = text[start:end]

        if reconstructed_page == original:
            results["exact_page_match"] += 1
        else:
            results["page_text_mismatch"] += 1
            errors.append((
                source, page, "page_text_mismatch",
                len(original), len(reconstructed_page)
            ))

        if i > 0:
            previous = spans[i - 1]
            previous_end = int(previous["end_offset"])

            if start == previous_end + 1:
                if text[previous_end:start] == "\n":
                    results["valid_separator"] += 1
                else:
                    results["invalid_separator"] += 1
                    errors.append((source, page, "invalid_separator"))
            else:
                results["invalid_span_gap"] += 1
                errors.append((source, page, "invalid_span_gap"))

print("\nDOCUMENTS :", len(documents))
print("PAGES EXTRACTION :", len(pages))

print("\nRESULTATS :")
for key, value in sorted(results.items()):
    print(f"{key:35} : {value}")

print("\nTOTAL PAGES VERIFIEES :", results["exact_page_match"])
print("TOTAL ERREURS :", len(errors))

if errors:
    print("\nEXEMPLES D'ERREURS :")
    for error in errors[:20]:
        print(error)

if (
    results["page_text_mismatch"] == 0
    and results["page_missing_in_extraction"] == 0
    and results["char_count_mismatch"] == 0
    and results["page_count_mismatch"] == 0
    and results["invalid_separator"] == 0
    and results["invalid_span_gap"] == 0
    and results["exact_page_match"] == len(pages)
):
    print("\nAUDIT INTEGRITE : REUSSI")
else:
    print("\nAUDIT INTEGRITE : ECHEC OU ANOMALIE A EXAMINER")

print("\nAucun fichier source n'a ete modifie.")
