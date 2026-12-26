# TunCase Frontend

Next.js chat UI for the FastAPI RAG backend, styled with Tailwind CSS and local shadcn/ui components. The browser calls the same-origin `/api/*` route; Next.js proxies those requests to FastAPI, so browser CORS configuration is not needed.

## Run locally

From this directory:

```powershell
Copy-Item .env.local.example .env.local
npm install
npm run dev
```

Keep the backend running in another terminal at `http://localhost:8000`. Open `http://localhost:3000`.

Set `API_BACKEND_URL` in `.env.local` if FastAPI uses another address. Restart `npm run dev` after changing it.

## Implemented

- POST SSE streaming to `/api/v1/chat/stream`, including status, sources, token, done, and error events
- Stop generation through `AbortController`
- Arabic text rendering, blinking streaming cursor, source citation chips, and responsive layout
- Source drawer with article/page/section, the indexed excerpt, relevance score, and copy-reference action
- TTFT, retrieval substage timings, LLM generation time, total duration, and average retrieved-source score
- Tailwind CSS design tokens and shadcn/ui primitives in `components/ui/`; `components.json` is configured for adding more components with the shadcn CLI
