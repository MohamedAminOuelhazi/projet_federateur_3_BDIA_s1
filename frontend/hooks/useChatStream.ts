"use client";

import { useCallback, useRef, useState } from "react";

export interface ChunkCitation {
  chunk_id: string;
  article_number: string | null;
  page: number | null;
  section: string | null;
  score: number;
  content_snippet: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  citations?: ChunkCitation[];
  ttft_ms?: number;
  retrieval_ms?: number;
  retrieval_components_ms?: { dense_total?: number; sparse?: number; rrf?: number; rerank?: number };
  generation_ms?: number;
  latency_ms?: number;
  token_count?: number;
}

export type StreamStatus = "idle" | "searching" | "reranking" | "streaming" | "done" | "error";

function newSessionId() {
  return crypto.randomUUID();
}

function nextPaintFrame() {
  return new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));
}

/** Read SSE data fields incrementally and pause between events so the browser can paint. */
async function* readSseData(response: Response): AsyncGenerator<string> {
  if (!response.body) throw new Error("The API response has no readable stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let dataLines: string[] = [];

  function* consumeLines(final = false): Generator<string> {
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      const line = buffer.slice(0, newline).replace(/\r$/, "");
      buffer = buffer.slice(newline + 1);
      if (line === "") {
        if (dataLines.length) yield dataLines.join("\n");
        dataLines = [];
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).replace(/^ /, ""));
      }
      // `event:` and `: ping` lines do not affect the JSON data payload.
      newline = buffer.indexOf("\n");
    }
    if (final && buffer.length) {
      const line = buffer.replace(/\r$/, "");
      buffer = "";
      if (line.startsWith("data:")) dataLines.push(line.slice(5).replace(/^ /, ""));
    }
    if (final && dataLines.length) {
      yield dataLines.join("\n");
      dataLines = [];
    }
  }

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (value) buffer += decoder.decode(value, { stream: !done });
      if (done) buffer += decoder.decode();
      for (const data of consumeLines(done)) yield data;
      if (done) break;
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

export function useChatStream(apiEndpoint = "/api/v1/chat/stream") {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [status, setStatus] = useState<StreamStatus>("idle");
  const [statusMessage, setStatusMessage] = useState("");
  const [selectedCitation, setSelectedCitation] = useState<ChunkCitation | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const sessionIdRef = useRef<string>("");

  const stopGeneration = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setStatus("idle");
    setStatusMessage("Generation stopped.");
  }, []);

  const sendMessage = useCallback(async (prompt: string) => {
    const cleanPrompt = prompt.trim();
    if (!cleanPrompt || abortRef.current) return;
    if (!sessionIdRef.current) sessionIdRef.current = newSessionId();
    const assistantId = crypto.randomUUID();
    setMessages((current) => [...current,
      { id: crypto.randomUUID(), role: "user", content: cleanPrompt },
      { id: assistantId, role: "assistant", content: "", citations: [], token_count: 0 },
    ]);
    setStatus("searching");
    setStatusMessage("Searching the legal corpus…");
    const controller = new AbortController();
    abortRef.current = controller;
    const startedAt = performance.now();
    let gotFirstToken = false;
    let gotDoneEvent = false;

    try {
      const response = await fetch(apiEndpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ prompt: cleanPrompt, session_id: sessionIdRef.current, top_k: 5, filters: {} }),
        signal: controller.signal,
        cache: "no-store",
      });
      if (!response.ok) throw new Error(`API returned ${response.status}`);
      if (!response.headers.get("content-type")?.includes("text/event-stream")) {
        throw new Error("API did not return an event stream");
      }

      for await (const rawData of readSseData(response)) {
        if (!rawData || rawData === "[DONE]") continue;
        const data = JSON.parse(rawData);
        if (data.type === "status") {
          setStatus(data.step === "reranking" ? "reranking" : "searching");
          setStatusMessage(data.message ?? "Working…");
        } else if (data.type === "sources") {
          setMessages((current) => current.map((message) => message.id === assistantId
            ? { ...message, citations: data.citations ?? [] } : message));
        } else if (data.type === "token") {
          if (!gotFirstToken) {
            gotFirstToken = true;
            const ttft = Math.round(performance.now() - startedAt);
            setMessages((current) => current.map((message) => message.id === assistantId ? { ...message, ttft_ms: ttft } : message));
          }
          setStatus("streaming");
          setStatusMessage("Generating answer…");
          setMessages((current) => current.map((message) => message.id === assistantId
            ? { ...message, content: message.content + (data.content ?? ""), token_count: (message.token_count ?? 0) + 1 }
            : message));
          // A frame boundary prevents a burst of buffered SSE messages from rendering as one final block.
          await nextPaintFrame();
        } else if (data.type === "done") {
          gotDoneEvent = true;
          setMessages((current) => current.map((message) => message.id === assistantId
            ? { ...message, retrieval_ms: data.retrieval_ms, retrieval_components_ms: data.retrieval_components_ms, generation_ms: data.generation_ms, latency_ms: data.total_latency_ms ?? Math.round(performance.now() - startedAt) }
            : message));
          setStatus("done");
          setStatusMessage("Answer complete.");
        } else if (data.type === "error") {
          throw new Error(data.message ?? "The RAG request failed.");
        }
      }
      if (!gotDoneEvent && !controller.signal.aborted) throw new Error("The stream ended before the API sent a done event.");
    } catch (error) {
      if (!controller.signal.aborted) {
        setStatus("error");
        setStatusMessage(error instanceof Error ? error.message : "Could not connect to the RAG API.");
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  }, [apiEndpoint]);

  const isBusy = status === "searching" || status === "reranking" || status === "streaming";
  return { messages, status, statusMessage, isBusy, selectedCitation, setSelectedCitation, sendMessage, stopGeneration };
}
