"use client";

import { useState } from "react";
import { Check, Copy, FileText } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import type { ChunkCitation } from "@/hooks/useChatStream";

export function SourceDrawer({ citation, onClose }: { citation: ChunkCitation | null; onClose: () => void }) {
  const [copied, setCopied] = useState(false);

  async function copyReference() {
    if (!citation) return;
    try {
      await navigator.clipboard.writeText(`Article ${citation.article_number ?? "?"}, page ${citation.page ?? "?"} · ${citation.chunk_id}`);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }

  return <Sheet open={!!citation} onOpenChange={(open) => { if (!open) onClose(); }}>
    <SheetContent className="flex flex-col gap-0 sm:max-w-md">
      {citation && <>
        <SheetHeader className="border-b px-6 py-5 pr-14">
          <div className="flex items-center gap-3"><div className="grid size-9 place-items-center rounded-lg bg-primary/10 text-primary"><FileText className="size-4" /></div><div><div className="text-[10px] font-semibold tracking-widest text-muted-foreground">SOURCE RETROUVÉE</div><SheetTitle className="mt-1">Article {citation.article_number ?? "—"}</SheetTitle></div></div>
          <SheetDescription>Code des sociétés commerciales · extrait exact retourné par la recherche documentaire.</SheetDescription>
        </SheetHeader>
        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          <Card><CardContent className="grid grid-cols-3 gap-3 p-4">
            <div><div className="mb-1.5 text-[10px] text-muted-foreground">Pertinence</div><Badge variant="secondary" className="bg-emerald-100 text-emerald-800">{Math.round(citation.score * 100)}%</Badge></div>
            <div><div className="mb-1.5 text-[10px] text-muted-foreground">Page</div><div className="text-sm font-semibold">{citation.page ?? "—"}</div></div>
            <div><div className="mb-1.5 text-[10px] text-muted-foreground">Section</div><div className="break-words text-sm font-semibold">{citation.section ?? "—"}</div></div>
          </CardContent></Card>
          <div><h3 className="mb-2 text-xs font-semibold">Extrait indexé dans Qdrant</h3><blockquote dir="auto" className="max-h-[48vh] overflow-auto whitespace-pre-wrap rounded-lg border bg-muted/40 p-4 text-sm leading-7">{citation.content_snippet}</blockquote></div>
          <div><div className="mb-1 text-[10px] text-muted-foreground">Identifiant du chunk</div><code className="break-all text-xs text-muted-foreground">{citation.chunk_id}</code></div>
          <Button variant="outline" className="w-full" onClick={copyReference}>{copied ? <Check className="size-4" /> : <Copy className="size-4" />}{copied ? "Référence copiée" : "Copier la référence"}</Button>
        </div>
      </>}
    </SheetContent>
  </Sheet>;
}
