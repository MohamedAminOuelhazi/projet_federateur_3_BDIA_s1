# -*- coding: utf-8 -*-
"""
Audit ciblé d'encodage et intégrité textuelle - RagTuncase AI
Exécution depuis la racine du projet:
python chunking/structure_aware/audit_arabic_integrity_v2_2.py
"""
import json, csv, re
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
REPORTS = ROOT / "chunking" / "structure_aware" / "reports"

FILES = {
    "extraction": ROOT / "extraction" / "extracted_v2.jsonl",
    "reconstruction": REPORTS / "reconstructed_documents_v2.jsonl",
    "chunks": REPORTS / "structure_aware_chunks_v2_2.jsonl",
    "subchunks": REPORTS / "adaptive_subchunks_v2_2.jsonl",
}

OUT_TXT = REPORTS / "audit_arabic_integrity_v2_2.txt"
OUT_CSV = REPORTS / "audit_arabic_integrity_details_v2_2.csv"

MOJIBAKE_MARKERS = [
    "\ufffd", "Ã", "Â", "â€", "ðŸ", "Ø", "Ù",
]
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
def read_jsonl(path):
    rows=[]
    with path.open("r",encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: rows.append(json.loads(line))
                except Exception as e: raise ValueError(f"{path}, ligne {n}: {e}")
    return rows

def suspicious(text):
    hits=[m for m in MOJIBAKE_MARKERS if m in text]
    return hits

def arabic_count(text):
    return len(ARABIC_RE.findall(text))

def inspect_text(stage, identifier, source, page, text):
    markers=suspicious(text)
    return {
        "stage":stage, "identifier":identifier, "source":source,
        "page":page, "char_count":len(text),
        "arabic_char_count":arabic_count(text),
        "arabic_present":arabic_count(text)>0,
        "replacement_char_count":text.count("\ufffd"),
        "suspected_mojibake":bool(markers),
        "mojibake_markers":";".join(markers),
        "sample":text[:250].replace("\n"," "),
    }

def main():
    missing=[k for k,p in FILES.items() if not p.exists()]
    if missing:
        raise FileNotFoundError("Fichiers absents: "+", ".join(f"{k}: {FILES[k]}" for k in missing))

    extraction=read_jsonl(FILES["extraction"])
    recon=read_jsonl(FILES["reconstruction"])
    chunks=read_jsonl(FILES["chunks"])
    subs=read_jsonl(FILES["subchunks"])

    extract_map={(r.get("source"),r.get("page")):r.get("text","") for r in extraction}
    recon_map={r.get("source"):r for r in recon}
    chunk_map={r.get("chunk_id"):r for r in chunks}
    sub_map={r.get("chunk_id"):r for r in subs}

    details=[]
    errors=[]
    consistency=Counter()

    # Audit extraction pages
    for r in extraction:
        details.append(inspect_text("extraction",f'{r.get("source")}_P{r.get("page")}',
                                    r.get("source"),r.get("page"),r.get("text","")))

    # Page-level comparison reconstruction vs extraction
    page_checks=0
    for d in recon:
        source=d.get("source")
        text=d.get("text","")
        spans=d.get("page_spans",[])
        for span in spans:
            p=span.get("page"); s=span.get("start_offset"); e=span.get("end_offset")
            if p is None or s is None or e is None:
                errors.append(f"{source}: span page/offset incomplet: {span}")
                continue
            extracted_text=extract_map.get((source,p))
            if extracted_text is None:
                errors.append(f"{source} page {p}: page absente extraction")
                continue
            reconstructed_slice=text[s:e]
            page_checks+=1
            if reconstructed_slice != extracted_text:
                errors.append(f"{source} page {p}: slice reconstruit != texte extrait")
            details.append(inspect_text("reconstruction",f"{source}_P{p}",source,p,reconstructed_slice))

    # Audit chunks against reconstructed documents
    chunk_checks=0
    for c in chunks:
        source=c.get("source"); s=c.get("start_offset"); e=c.get("end_offset")
        d=recon_map.get(source)
        txt=c.get("text","")
        if d is None or s is None or e is None:
            errors.append(f"{c.get('chunk_id')}: source/offset/document manquant")
            continue
        doc_text=d.get("text","")
        chunk_checks+=1
        if doc_text[s:e] != txt:
            errors.append(f"{c.get('chunk_id')}: chunk != slice document")
        details.append(inspect_text("chunk",c.get("chunk_id"),source,
                                   c.get("page_start"),txt))

    # Audit adaptive subchunks against document slice and parent coverage
    sub_checks=0
    children_by_parent={}
    for c in subs:
        parent_id=c.get("parent_chunk_id")
        children_by_parent.setdefault(parent_id,[]).append(c)
        source=c.get("source"); s=c.get("start_offset"); e=c.get("end_offset")
        d=recon_map.get(source); txt=c.get("text","")
        if d is None or s is None or e is None:
            errors.append(f"{c.get('chunk_id')}: offset/source/document manquant")
            continue
        doc_text=d.get("text","")
        sub_checks+=1
        if doc_text[s:e] != txt:
            errors.append(f"{c.get('chunk_id')}: sous-chunk != slice document")
        details.append(inspect_text("subchunk",c.get("chunk_id"),source,
                                   c.get("page_start"),txt))

    # Parent reconstruction: each subchunk group should reproduce its parent exactly
    parent_checks=0
    for parent_id,kids in children_by_parent.items():
        parent=chunk_map.get(parent_id)
        if parent is None:
            errors.append(f"{parent_id}: parent original introuvable")
            continue
        kids=sorted(kids,key=lambda x:x.get("subchunk_index",0))
        rebuilt="".join(k.get("text","") for k in kids)
        parent_checks+=1
        if rebuilt != parent.get("text",""):
            errors.append(f"{parent_id}: concaténation enfants != parent")
        for left,right in zip(kids,kids[1:]):
            if left.get("end_offset") != right.get("start_offset"):
                errors.append(f"{parent_id}: gap/overlap offsets enfants")

    # Stage-level suspicious summary
    stage_summary={}
    for stage in ["extraction","reconstruction","chunk","subchunk"]:
        rows=[r for r in details if r["stage"]==stage]
        stage_summary[stage]={
            "records":len(rows),
            "records_with_arabic":sum(r["arabic_present"] for r in rows),
            "suspected_mojibake_records":sum(r["suspected_mojibake"] for r in rows),
            "replacement_char_records":sum(r["replacement_char_count"]>0 for r in rows),
            "total_chars":sum(r["char_count"] for r in rows),
        }

    # CSV details
    with OUT_CSV.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0].keys()) if details else [])
        if details: writer.writeheader(); writer.writerows(details)

    lines=[
        "AUDIT ENCODAGE ARABE ET INTEGRITE TEXTUELLE V2.2",
        "="*75,
        f"Extraction records/pages: {len(extraction)}",
        f"Documents reconstruits: {len(recon)}",
        f"Chunks V2.2: {len(chunks)}",
        f"Adaptive subchunks: {len(subs)}",
        "",
        "CONTROLES DE COMPARAISON EXACTE:",
        f"Pages reconstruites comparées à l'extraction: {page_checks}",
        f"Chunks comparés au document: {chunk_checks}",
        f"Sous-chunks comparés au document: {sub_checks}",
        f"Parents reconstitués par concaténation des enfants: {parent_checks}",
        "",
        "INDICATEURS SUSPECTS (heuristique, pas diagnostic de corruption):",
    ]
    for stage,stats in stage_summary.items():
        lines.append(
            f"{stage}: records={stats['records']}, arabe={stats['records_with_arabic']}, "
            f"mojibake_suspect={stats['suspected_mojibake_records']}, "
            f"replacement_char={stats['replacement_char_records']}, "
            f"chars={stats['total_chars']}"
        )
    lines += [
        "",
        "ERREURS D'INTEGRITE:",
        f"Total: {len(errors)}",
    ]
    lines.extend(f"- {e}" for e in errors[:300])
    if len(errors)>300:
        lines.append(f"... {len(errors)-300} autres erreurs non affichées")
    lines += [
        "",
        "FICHIERS:",
        str(OUT_TXT),
        str(OUT_CSV),
        "",
        "NOTE: les marqueurs de mojibake sont heuristiques et peuvent produire des faux positifs.",
    ]
    OUT_TXT.write_text("\n".join(lines),encoding="utf-8")
    print("\n".join(lines))

if __name__=="__main__":
    main()
