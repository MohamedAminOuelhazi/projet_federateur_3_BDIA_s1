import json
from pathlib import Path

INPUT_PATH = Path("extraction/extracted_v2.jsonl")
OUTPUT_PATH = Path("chunking/structure_aware/reports/reconstructed_documents_v2.jsonl")

def reconstruct_documents(records):
    documents = {}

    for record in records:
        source = record["source"]
        documents.setdefault(source, []).append(record)

    reconstructed = []

    for source, pages in documents.items():
        pages = sorted(pages, key=lambda x: int(x["page"]))

        full_text = ""
        page_spans = []

        for i, page in enumerate(pages):
            page_text = page["text"] or ""

            if i > 0:
                full_text += "\n"

            start_offset = len(full_text)
            full_text += page_text
            end_offset = len(full_text)

            page_spans.append({
                "page": int(page["page"]),
                "start_offset": start_offset,
                "end_offset": end_offset
            })

        reconstructed.append({
            "source": source,
            "page_count": len(pages),
            "start_page": int(pages[0]["page"]),
            "end_page": int(pages[-1]["page"]),
            "char_count": len(full_text),
            "page_spans": page_spans,
            "text": full_text
        })

    return reconstructed


def main():
    REPORTS_DIR = OUTPUT_PATH.parent
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    records = []

    with INPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    documents = reconstruct_documents(records)

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    print("\n========== RECONSTRUCTION V2 ==========\n")
    print("Pages input :", len(records))
    print("Documents  :", len(documents))
    print("Characters :", sum(d["char_count"] for d in documents))
    print("Output     :", OUTPUT_PATH)

    print("\n========== STATISTIQUES ==========\n")

    lengths = [d["char_count"] for d in documents]

    print("Document min :", min(lengths))
    print("Document max :", max(lengths))
    print("Document mean:", round(sum(lengths)/len(lengths), 2))

    print("\n========== VALIDATION ==========\n")

    errors = 0

    for doc in documents:
        rebuilt = ""

        for i, span in enumerate(doc["page_spans"]):
            if i > 0:
                rebuilt += "\n"

            page_text = doc["text"][
                span["start_offset"]:span["end_offset"]
            ]

            rebuilt += page_text

        if rebuilt != doc["text"]:
            errors += 1

    print("Reconstruction errors:", errors)
    print("Documents reconstructed:", len(documents))
    print("Pages represented:", sum(d["page_count"] for d in documents))

    print("\n========== FIN ==========\n")


if __name__ == "__main__":
    main()
