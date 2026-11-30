# -*- coding: utf-8 -*-
"""
Adaptive Subchunker V2.2
------------------------
Subdivise les chunks V2.2 volumineux en conservant le texte, les offsets
globaux, les pages et la traçabilité parent/enfant.

Par défaut, seuls initial_context et unsegmented_document sont subdivisés.
Les chunks juridiques individual_ground/grouped_ground restent intacts et
sont signalés lorsqu'ils dépassent MAX_CHARS.

Usage (depuis la racine du projet):
    python chunking/structure_aware/adaptive_subchunker_v2_2.py

Option:
    python chunking/structure_aware/adaptive_subchunker_v2_2.py --split-legal-grounds
"""

from __future__ import annotations

import argparse
import json
import re
import hashlib
from pathlib import Path
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "chunking" / "structure_aware" / "reports"

INPUT_CHUNKS = REPORTS / "structure_aware_chunks_v2_2.jsonl"
INPUT_DOCS = REPORTS / "reconstructed_documents_v2.jsonl"

OUTPUT_JSONL = REPORTS / "adaptive_subchunks_v2_2.jsonl"
OUTPUT_PARENT_CSV = REPORTS / "adaptive_subchunk_parent_quality_v2_2.csv"
OUTPUT_CHILD_CSV = REPORTS / "adaptive_subchunk_quality_v2_2.csv"
OUTPUT_REPORT = REPORTS / "adaptive_subchunker_report_v2_2.txt"

TARGET_CHARS = 4500
MAX_CHARS = 6000
MIN_CHARS = 3000

DEFAULT_ELIGIBLE = {"initial_context", "unsegmented_document"}
LEGAL_CATEGORIES = {"individual_ground", "grouped_ground"}

# Priorité de sélection des coupures, du plus structurel au moins structurel.
BREAK_PATTERNS = [
    (100, r"\n\s*\n"),                       # paragraphes séparés
    (90, r"\n"),                             # ligne
    (80, r"(?<=[.!؟?؛])\s+"),               # ponctuation de fin
    (65, r"(?<=[،؛:])\s+"),                 # ponctuation intermédiaire
    (45, r"\s+"),                            # espace
]

def read_jsonl(path):
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception as exc:
                raise ValueError(f"JSON invalide ligne {line_no} ({path}): {exc}")
    return records

def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def stable_child_id(parent_id, index, total):
    if total == 1:
        return parent_id
    return f"{parent_id}__SC{index:02d}"

def get_pages_for_interval(page_spans, start, end):
    """Retourne les pages qui intersectent un intervalle global [start,end)."""
    pages = []
    for span in page_spans:
        s = span.get("start_offset")
        e = span.get("end_offset")
        p = span.get("page")
        if s is None or e is None or p is None:
            continue
        if s < end and e > start:
            pages.append(p)
    if pages:
        return min(pages), max(pages)
    return None, None

def candidates(text, start, end):
    """Candidats de coupure dans [start,end], notés selon leur structure."""
    found = []
    window = text[start:end]
    for score, pattern in BREAK_PATTERNS:
        for match in re.finditer(pattern, window):
            pos = start + match.end()
            if start < pos < end:
                found.append((pos, score))
    # Dédupliquer par position en conservant le meilleur score.
    best = {}
    for pos, score in found:
        best[pos] = max(score, best.get(pos, -1))
    return [(pos, score) for pos, score in best.items()]

def choose_cut(text, start, hard_end, target, min_chars):
    """Choisit une coupure proche de target, sans dépasser hard_end."""
    lower = start + min_chars
    upper = hard_end
    if upper <= lower:
        return hard_end, "fallback_hard"

    cand = candidates(text, lower, upper)
    if cand:
        # Préférence: score structurel, puis proximité de la cible.
        pos, score = max(cand, key=lambda x: (x[1], -abs(x[0] - target)))
        return pos, "structural"

    # Fallback: espace le plus proche de la cible dans la plage admissible.
    fallback = [m.end() for m in re.finditer(r"\s+", text[lower:upper])]
    fallback = [lower + p for p in fallback]
    if fallback:
        pos = min(fallback, key=lambda p: abs(p - target))
        return pos, "fallback_whitespace"
    return hard_end, "fallback_hard"

def split_text(text, target=TARGET_CHARS, max_chars=MAX_CHARS, min_chars=MIN_CHARS):
    """Retourne les intervalles locaux (start,end) et les méthodes de coupe."""
    if len(text) <= max_chars:
        return [(0, len(text), "not_split")]

    intervals = []
    start = 0
    methods = []
    while len(text) - start > max_chars:
        hard_end = min(start + max_chars, len(text))
        target_pos = min(start + target, hard_end)
        cut, method = choose_cut(text, start, hard_end, target_pos, min_chars)
        if cut <= start or cut >= len(text):
            cut = hard_end
            method = "fallback_hard"
        intervals.append((start, cut, method))
        methods.append(method)
        start = cut

    if start < len(text):
        intervals.append((start, len(text), methods[-1] if methods else "not_split"))
    return intervals

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split-legal-grounds",
        action="store_true",
        help="Autorise aussi la subdivision des individual_ground/grouped_ground dépassant MAX_CHARS."
    )
    args = parser.parse_args()

    if not INPUT_CHUNKS.exists():
        raise FileNotFoundError(INPUT_CHUNKS)
    if not INPUT_DOCS.exists():
        raise FileNotFoundError(INPUT_DOCS)

    chunks = read_jsonl(INPUT_CHUNKS)
    docs = read_jsonl(INPUT_DOCS)

    docs_by_source = {d["source"]: d for d in docs}
    eligible = set(DEFAULT_ELIGIBLE)
    if args.split_legal_grounds:
        eligible |= LEGAL_CATEGORIES

    output = []
    parent_rows = []
    child_rows = []
    errors = []
    warnings = []

    seen_child_ids = set()
    total_splits = 0
    total_children = 0
    methods_counter = Counter()

    for chunk in chunks:
        source = chunk.get("source")
        parent_id = chunk.get("chunk_id")
        text = chunk.get("text", "")
        category = chunk.get("category", "")
        global_start = chunk.get("start_offset")
        global_end = chunk.get("end_offset")

        if not isinstance(text, str) or not text:
            errors.append(f"{parent_id}: texte vide ou invalide")
            continue
        if global_start is None or global_end is None:
            errors.append(f"{parent_id}: offsets manquants")
            continue
        if global_end - global_start != len(text):
            errors.append(
                f"{parent_id}: incohérence offset/longueur "
                f"(end-start={global_end-global_start}, len(text)={len(text)})"
            )
            continue

        doc = docs_by_source.get(source)
        if doc is None:
            errors.append(f"{parent_id}: document reconstruit absent ({source})")
            continue
        page_spans = doc.get("page_spans", [])
        doc_text = doc.get("text", "")
        if global_end > len(doc_text) or global_start < 0:
            errors.append(f"{parent_id}: offsets hors document")
            continue
        if doc_text[global_start:global_end] != text:
            errors.append(f"{parent_id}: texte du chunk différent de la slice document")
            continue

        should_split = len(text) > MAX_CHARS and category in eligible
        intervals = split_text(text) if should_split else [(0, len(text), "not_split")]
        if should_split:
            total_splits += 1

        total_children += len(intervals)
        parent_methods = []
        for i, (local_s, local_e, method) in enumerate(intervals, 1):
            child_text = text[local_s:local_e]
            child_start = global_start + local_s
            child_end = global_start + local_e
            page_start, page_end = get_pages_for_interval(page_spans, child_start, child_end)

            child = dict(chunk)
            child["text"] = child_text
            child["parent_chunk_id"] = parent_id
            child["subchunk_index"] = i
            child["subchunk_count"] = len(intervals)
            child["chunk_id"] = stable_child_id(parent_id, i, len(intervals))
            child["start_offset"] = child_start
            child["end_offset"] = child_end
            child["char_count"] = len(child_text)
            child["page_start"] = page_start if page_start is not None else chunk.get("page_start")
            child["page_end"] = page_end if page_end is not None else chunk.get("page_end")
            child["page"] = child["page_start"] if child["page_start"] == child["page_end"] else None
            child["is_subdivided"] = len(intervals) > 1
            child["subdivision_method"] = method
            child["subdivision_quality"] = (
                "structural" if method == "structural" else
                "fallback" if method.startswith("fallback") else "not_subdivided"
            )
            child["adaptive_target_chars"] = TARGET_CHARS
            child["adaptive_max_chars"] = MAX_CHARS
            child["adaptive_min_chars"] = MIN_CHARS

            if child["chunk_id"] in seen_child_ids:
                errors.append(f"ID enfant dupliqué: {child['chunk_id']}")
            seen_child_ids.add(child["chunk_id"])

            if child_start < global_start or child_end > global_end or child_start >= child_end:
                errors.append(f"{parent_id}: intervalle enfant invalide {child_start}:{child_end}")
            if doc_text[child_start:child_end] != child_text:
                errors.append(f"{parent_id}: vérification slice enfant échouée")
            methods_counter[method] += 1
            parent_methods.append(method)
            output.append(child)

            child_rows.append({
                "parent_chunk_id": parent_id,
                "child_chunk_id": child["chunk_id"],
                "source": source,
                "category": category,
                "ground_type": chunk.get("ground_type"),
                "boundary_id": chunk.get("boundary_id"),
                "subchunk_index": i,
                "subchunk_count": len(intervals),
                "page_start": child["page_start"],
                "page_end": child["page_end"],
                "start_offset": child_start,
                "end_offset": child_end,
                "char_count": len(child_text),
                "is_subdivided": child["is_subdivided"],
                "subdivision_method": method,
                "subdivision_quality": child["subdivision_quality"],
                "evaluation_role": chunk.get("evaluation_role"),
                "segmentation_status": chunk.get("segmentation_status"),
            })

        parent_rows.append({
            "parent_chunk_id": parent_id,
            "source": source,
            "category": category,
            "ground_type": chunk.get("ground_type"),
            "boundary_id": chunk.get("boundary_id"),
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "start_offset": global_start,
            "end_offset": global_end,
            "parent_char_count": len(text),
            "child_count": len(intervals),
            "is_subdivided": len(intervals) > 1,
            "eligible_for_subdivision": category in eligible,
            "oversized_but_preserved": len(text) > MAX_CHARS and category not in eligible,
            "methods": "|".join(parent_methods),
        })

        if len(text) > MAX_CHARS and category not in eligible:
            warnings.append(
                f"{parent_id}: {len(text)} caractères, catégorie protégée ({category})"
            )

    # Contrôle: conservation exacte de l'ordre et du texte par parent.
    grouped = defaultdict(list)
    for child in output:
        grouped[child["parent_chunk_id"]].append(child)
    source_chunks = {c["chunk_id"]: c for c in chunks}
    for parent_id, children in grouped.items():
        children.sort(key=lambda x: x["subchunk_index"])
        parent_text = source_chunks[parent_id]["text"]
        rebuilt = "".join(c["text"] for c in children)
        if rebuilt != parent_text:
            errors.append(f"{parent_id}: reconstruction parent par concaténation échouée")
        expected_start = source_chunks[parent_id]["start_offset"]
        expected_end = source_chunks[parent_id]["end_offset"]
        if children[0]["start_offset"] != expected_start or children[-1]["end_offset"] != expected_end:
            errors.append(f"{parent_id}: couverture offsets enfants incomplète")
        for left, right in zip(children, children[1:]):
            if left["end_offset"] != right["start_offset"]:
                errors.append(f"{parent_id}: gap ou overlap entre enfants")

    # Chaque parent doit avoir au moins un enfant.
    if len(parent_rows) != len(chunks):
        errors.append(f"Nombre de parents traité {len(parent_rows)} != nombre d'entrée {len(chunks)}")

    # Écriture des sorties même si erreurs, afin de faciliter le diagnostic;
    # la validation finale n'autorise cependant pas le passage à l'ingestion.
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT_JSONL, output)

    import csv
    def write_csv(path, rows):
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(OUTPUT_PARENT_CSV, parent_rows)
    write_csv(OUTPUT_CHILD_CSV, child_rows)

    sizes = [len(c["text"]) for c in output]
    cat_counts = Counter(c.get("category") for c in output)
    report = [
        "ADAPTIVE SUBCHUNKER V2.2 - RAPPORT",
        "=" * 70,
        f"Chunks entrée: {len(chunks)}",
        f"Parents traités: {len(parent_rows)}",
        f"Chunks sortie: {len(output)}",
        f"Parents subdivisés: {total_splits}",
        f"Total enfants générés (incluant non subdivisés): {total_children}",
        f"Seuil cible: {TARGET_CHARS}",
        f"Seuil max: {MAX_CHARS}",
        f"Seuil min de coupure: {MIN_CHARS}",
        f"Grounds subdivisés autorisés: {args.split_legal_grounds}",
        "",
        "Répartition catégories (sortie):",
    ]
    report.extend(f"  {k}: {v}" for k, v in sorted(cat_counts.items()))
    report += [
        "",
        "Méthodes de subdivision/coupure:",
    ]
    report.extend(f"  {k}: {v}" for k, v in sorted(methods_counter.items()))
    report += [
        "",
        "Taille des enfants:",
        f"  min: {min(sizes) if sizes else 0}",
        f"  moyenne: {sum(sizes)/len(sizes):.2f}" if sizes else "  moyenne: 0",
        f"  max: {max(sizes) if sizes else 0}",
        f"  enfants > MAX_CHARS: {sum(s > MAX_CHARS for s in sizes)}",
        "",
        f"ERREURS: {len(errors)}",
    ]
    report.extend(f"  - {e}" for e in errors)
    report += [
        "",
        f"AVERTISSEMENTS: {len(warnings)}",
    ]
    report.extend(f"  - {w}" for w in warnings)
    report += [
        "",
        "FICHIERS:",
        f"  JSONL: {OUTPUT_JSONL}",
        f"  CSV parents: {OUTPUT_PARENT_CSV}",
        f"  CSV enfants: {OUTPUT_CHILD_CSV}",
        f"  Rapport: {OUTPUT_REPORT}",
        "",
        "VERDICT: " + ("VALIDATION OK" if not errors else "VALIDATION ÉCHOUÉE - ne pas ingérer"),
    ]
    OUTPUT_REPORT.write_text("\n".join(report), encoding="utf-8")

    print("\n".join(report))
    if errors:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
