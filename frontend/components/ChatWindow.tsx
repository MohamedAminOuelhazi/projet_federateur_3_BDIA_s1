"use client";

import { type FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { Activity, BookOpenText, Send, Sparkles, Square } from "lucide-react";
import { AnalyticsDashboard } from "./AnalyticsDashboard";
import { SourceDrawer } from "./SourceDrawer";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Textarea } from "@/components/ui/textarea";
import { useChatStream, type ChunkCitation } from "@/hooks/useChatStream";

function answerWithCitationButtons(content: string, citations: ChunkCitation[], onSelect: (citation: ChunkCitation) => void) {
  return content.split(/(\[\d+\])/g).map((piece, index) => {
    const match = piece.match(/^\[(\d+)\]$/);
    const citation = match ? citations[Number(match[1]) - 1] : undefined;
    return citation
      ? <button type="button" className="mx-0.5 rounded bg-primary/10 px-1 font-semibold text-primary hover:bg-primary/20" key={`${piece}-${index}`} onClick={() => onSelect(citation)}>{piece}</button>
      : <span key={index}>{piece}</span>;
  });
}

export function ChatWindow() {
  const [prompt, setPrompt] = useState("");
  const { messages, status, statusMessage, isBusy, selectedCitation, setSelectedCitation, sendMessage, stopGeneration } = useChatStream();
  const endRef = useRef<HTMLDivElement>(null);
  const latestAnswer = [...messages].reverse().find((message) => message.role === "assistant");
  const averageConfidence = useMemo(() => {
    const scores = latestAnswer?.citations?.map((citation) => citation.score) ?? [];
    return scores.length ? scores.reduce((sum, score) => sum + score, 0) / scores.length : 0;
  }, [latestAnswer?.citations]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, status]);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (isBusy || !prompt.trim()) return;
    const question = prompt;
    setPrompt("");
    void sendMessage(question);
  }

  return <main className="flex min-h-svh flex-col bg-background text-foreground">
    <header className="sticky top-0 z-10 flex h-[68px] items-center justify-between border-b bg-background/95 px-4 backdrop-blur sm:px-8">
      <div className="flex items-center gap-3">
        <div className="grid size-10 place-items-center rounded-xl bg-primary text-primary-foreground shadow-sm"><Sparkles className="size-5" /></div>
        <div><div className="font-semibold tracking-tight">TunCase</div><div className="text-xs text-muted-foreground">Assistant juridique · RAG hybride</div></div>
      </div>
      <Badge variant="outline" className="gap-2 rounded-full px-3 py-1.5 text-xs font-medium"><span className="size-2 rounded-full bg-emerald-500" />FastAPI streaming</Badge>
    </header>

    <section className="mx-auto grid w-full max-w-6xl flex-1 grid-cols-1 gap-5 px-3 py-5 sm:px-5 lg:grid-cols-[minmax(0,1fr)_18rem]">
      <div className="min-h-[45vh] space-y-5 pb-6">
        {messages.length === 0 && <div className="flex min-h-[54vh] flex-col items-center justify-center px-5 text-center">
          <div className="mb-5 grid size-14 place-items-center rounded-2xl bg-primary/10 text-primary"><BookOpenText className="size-7" /></div>
          <p className="mb-2 text-[10px] font-semibold tracking-[0.18em] text-muted-foreground">CODE DES SOCIÉTÉS COMMERCIALES</p>
          <h1 className="text-balance text-3xl font-semibold tracking-tight sm:text-4xl">Posez votre question juridique</h1>
          <p className="mt-3 max-w-lg text-sm leading-6 text-muted-foreground">Les réponses s’appuient sur les articles retrouvés dans votre corpus. Cliquez sur une source pour consulter son extrait.</p>
          <Button variant="outline" className="mt-6 h-auto gap-3 whitespace-normal text-left" onClick={() => setPrompt("ما هي أنواع المساهمات في الشركة، وأيها لا يدخل في رأس المال؟")}>Essayer une question sur les apports <span aria-hidden="true">→</span></Button>
        </div>}

        {messages.map((message) => <article key={message.id} className={`flex items-start gap-3 ${message.role === "user" ? "flex-row-reverse" : ""}`}>
          <div className={`mt-1 grid h-8 shrink-0 place-items-center rounded-xl px-2 text-[10px] font-semibold ${message.role === "assistant" ? "bg-primary/10 text-primary" : "bg-slate-800 text-white"}`}>{message.role === "assistant" ? <Sparkles className="size-4" /> : "Vous"}</div>
          <div className="min-w-0 max-w-[88%] space-y-2 sm:max-w-[78%]">
            <div dir="auto" className={`whitespace-pre-wrap break-words rounded-2xl border px-4 py-3 text-sm leading-7 shadow-sm ${message.role === "user" ? "rounded-tr-sm border-primary bg-primary text-primary-foreground" : "rounded-tl-sm bg-card"}`}>
              {message.content ? (message.role === "assistant" ? answerWithCitationButtons(message.content, message.citations ?? [], setSelectedCitation) : message.content) : (isBusy && message.role === "assistant" ? <span className="text-muted-foreground">Préparation de la réponse…</span> : null)}
              {message.role === "assistant" && isBusy && message.id === latestAnswer?.id && message.content && <span className="stream-cursor" />}
            </div>
            {message.role === "assistant" && !!message.citations?.length && <div className="flex flex-wrap items-center gap-1.5 pl-1"><span className="mr-1 text-[10px] text-muted-foreground">Sources</span>{message.citations.map((citation, index) => <Button key={citation.chunk_id} variant="outline" size="sm" className="h-7 gap-1.5 px-2 text-[10px]" onClick={() => setSelectedCitation(citation)}><span>[{index + 1}]</span>Art. {citation.article_number ?? "—"}<span className="text-muted-foreground">{Math.round(citation.score * 100)}%</span></Button>)}</div>}
            {message.role === "assistant" && (message.ttft_ms !== undefined || message.latency_ms !== undefined) && <div className="flex gap-3 pl-1 text-[10px] text-muted-foreground">{message.ttft_ms !== undefined && <span>TTFT {message.ttft_ms} ms</span>}{message.latency_ms !== undefined && <span>Total {Math.round(message.latency_ms)} ms</span>}</div>}
          </div>
        </article>)}
        {isBusy && <div className="flex items-center gap-2 pl-11 text-xs text-muted-foreground"><span className="size-3 animate-spin rounded-full border-2 border-primary/20 border-t-primary" />{statusMessage}</div>}
        {status === "error" && <Card className="border-destructive/30 bg-destructive/5"><CardContent className="p-3 text-sm text-destructive" role="alert">{statusMessage}</CardContent></Card>}
        <div ref={endRef} />
      </div>

      <aside className="h-fit space-y-3 lg:sticky lg:top-20">
        <Card><CardContent className="p-4"><div className="mb-3 flex items-center gap-2 text-sm font-semibold"><Activity className="size-4 text-primary" />Mesures de la réponse</div>{latestAnswer ? <AnalyticsDashboard ttftMs={latestAnswer.ttft_ms ?? 0} retrievalMs={Math.round(latestAnswer.retrieval_ms ?? 0)} retrievalParts={latestAnswer.retrieval_components_ms} generationMs={Math.round(latestAnswer.generation_ms ?? 0)} totalLatencyMs={Math.round(latestAnswer.latency_ms ?? 0)} averageConfidence={averageConfidence} /> : <p className="text-xs leading-5 text-muted-foreground">Les mesures apparaîtront après votre première question.</p>}<p className="mt-3 border-t pt-3 text-[10px] leading-4 text-muted-foreground">Le score résume les sources retrouvées et ne garantit pas la justesse juridique.</p></CardContent></Card>
      </aside>
    </section>

    <footer className="sticky bottom-0 z-10 border-t bg-background/95 px-3 py-3 backdrop-blur sm:px-5">
      <form onSubmit={submit} className="mx-auto max-w-4xl rounded-xl border bg-card p-2 shadow-sm">
        <Textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); event.currentTarget.form?.requestSubmit(); } }} placeholder="Posez une question sur le droit des sociétés…" rows={1} disabled={isBusy} aria-label="Question" className="min-h-10 resize-y border-0 px-2 py-2 shadow-none focus-visible:ring-0 focus-visible:ring-offset-0" />
        <div className="flex items-center justify-between gap-3 px-1 pt-1"><span className="hidden text-[10px] text-muted-foreground sm:inline">Entrée pour envoyer · Maj + Entrée pour une nouvelle ligne</span>{isBusy ? <Button type="button" variant="destructive" size="sm" onClick={stopGeneration}><Square className="size-3.5 fill-current" />Arrêter</Button> : <Button type="submit" size="sm" disabled={!prompt.trim()}><Send className="size-3.5" />Envoyer</Button>}</div>
      </form>
    </footer>
    <SourceDrawer citation={selectedCitation} onClose={() => setSelectedCitation(null)} />
  </main>;
}
