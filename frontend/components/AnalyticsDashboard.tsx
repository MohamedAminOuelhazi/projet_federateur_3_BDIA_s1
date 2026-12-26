import { Activity, Clock3, Database, SearchCheck, Sparkles } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";

export function AnalyticsDashboard({ ttftMs, retrievalMs, retrievalParts, generationMs, totalLatencyMs, averageConfidence }: { ttftMs: number; retrievalMs: number; retrievalParts?: { dense_total?: number; sparse?: number; rrf?: number; rerank?: number }; generationMs: number; totalLatencyMs: number; averageConfidence: number }) {
  const retrievalDetail = retrievalParts
    ? `Dense ${Math.round(retrievalParts.dense_total ?? 0)} · BM25 ${Math.round(retrievalParts.sparse ?? 0)} · RRF ${Math.round(retrievalParts.rrf ?? 0)} · rerank ${Math.round(retrievalParts.rerank ?? 0)} ms`
    : "Recherche des sources · API";
  const metrics = [
    { label: "TTFT", value: ttftMs ? `${ttftMs} ms` : "—", detail: "Jusqu’au 1er token", icon: Clock3 },
    { label: "Recherche", value: retrievalMs ? `${retrievalMs} ms` : "—", detail: retrievalDetail, icon: Database },
    { label: "Génération LLM", value: generationMs ? `${generationMs} ms` : "—", detail: "Premier au dernier fragment", icon: Sparkles },
    { label: "Durée totale", value: totalLatencyMs ? `${totalLatencyMs} ms` : "—", detail: "Recherche + génération + sauvegarde", icon: Activity },
    { label: "Score moyen", value: averageConfidence ? `${Math.round(averageConfidence * 100)}%` : "—", detail: "Pertinence des sources", icon: SearchCheck },
  ];
  return <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-1">{metrics.map(({ label, value, detail, icon: Icon }) => <Card key={label} className="border-0 bg-muted/50 shadow-none"><CardContent className="flex items-center gap-3 p-3"><div className="grid size-9 shrink-0 place-items-center rounded-lg bg-primary/10 text-primary"><Icon className="size-4" /></div><div className="min-w-0"><div className="text-[10px] font-medium text-muted-foreground">{label}</div><div className="text-sm font-semibold tabular-nums">{value}</div><div className="truncate text-[9px] text-muted-foreground" title={detail}>{detail}</div></div></CardContent></Card>)}</div>;
}
