# TunCase — Assistant RAG en droit commercial tunisien

## Objectif

Construire un assistant de recherche documentaire pour le droit commercial tunisien. La première version se concentre sur la recherche et l’explication en arabe des articles du *Code des sociétés commerciales* fourni dans `data/raw/`. Les réponses doivent renvoyer aux articles et pages sources.

Le projet vise à évoluer vers la jurisprudence commerciale tunisienne lorsque des décisions judiciaires adaptées seront disponibles. Le corpus actuel est un texte législatif : il ne permet pas, à lui seul, de répondre comme s’il contenait des décisions de jurisprudence.

## Équipe

| Membre | Responsabilité initiale |
| --- | --- |
| Mohamed Amine Ouelhazi | Cadrage produit, corpus et validation métier |
| Samer Soltani | Ingestion, retrieval et backend |
| Sirine Rahal | Interface, expérience utilisateur et qualité |

Cette répartition est une proposition de départ à ajuster selon les compétences et la charge de l’équipe.

## Corpus initial

- `data/raw/Code des sociétés commerciales arabe.pdf`
- PDF arabe de 104 pages, texte extractible. Le document porte sur le Code tunisien des sociétés commerciales et contient des références à des modifications législatives.
- À l’indexation, conserver au minimum l’identifiant du document, le numéro de page, le numéro d’article quand il est détectable, le titre/section et le texte du passage.
- Le document fourni doit être traité comme une source datée. Vérifier séparément la version juridique applicable avant de présenter une réponse comme état actuel du droit.

## Parcours de réponse visé

```mermaid
flowchart LR
  U[Question utilisateur] --> API[API FastAPI]
  API --> E[Extraction et découpage avec métadonnées]
  E --> V[Embeddings BGE-M3]
  V --> Q[(Qdrant)]
  API --> H[Recherche dense + BM25]
  Q --> H
  H --> R[Fusion RRF + reranking]
  R --> L[LLM avec contexte et consigne de citation]
  L --> S[Réponse en streaming SSE + références]
  S --> U
```

L’architecture est une cible initiale à valider au fil des séances. La stack du cours prévoit FastAPI asynchrone, Pydantic v2, Qdrant, recherche dense et BM25 fusionnées par RRF, Cross-Encoder, streaming SSE et évaluation avec un jeu de questions de référence.

## Garde-fous

- Répondre à partir des extraits retrouvés et afficher les références d’article/page.
- Si le corpus ne permet pas d’établir une réponse, le dire explicitement.
- Distinguer le texte législatif fourni des décisions de jurisprudence.
- Ne pas présenter une réponse comme un avis juridique ni comme une vérification de la version en vigueur.
- Ne jamais commiter `.env`, clés API, mots de passe ou autres secrets.

## Mesures cibles initiales

Ces valeurs sont des objectifs à mesurer, pas des résultats acquis.

| Mesure | Cible de départ |
| --- | ---: |
| Recall@5 sur questions annotées | ≥ 0,85 |
| Faithfulness (Ragas) | ≥ 0,85 |
| Answer Relevance (Ragas) | ≥ 0,80 |
| TTFT | < 800 ms, à valider sur l’environnement et le fournisseur LLM retenus |

Les seuils seront révisés après constitution d’un jeu de questions/réponses de référence et mesure d’une baseline.

## Organisation du dépôt

```text
Project/
├── data/raw/                 # Corpus source fourni
├── docs/
│   ├── project_framing.md    # Cadrage Session 1
│   ├── backlog_moscow.md     # Backlog priorisé Session 1
│   └── fiche_evaluation_ia.md
├── app/services/rag_engine.py
├── scripts/                  # Ingestion, dense search, hybrid demo, evaluation
├── frontend/                 # Next.js streaming chat, source drawer and metrics
├── data/benchmark_golden.json
├── .env.example
├── .gitignore
├── docker-compose.yml
└── README.md
```

## Frontend streaming UI (Session 5)

The Next.js interface lives in `frontend/`. It consumes `POST /api/v1/chat/stream` through a same-origin Next.js rewrite to FastAPI, so no CORS change is needed. The UI shows streamed answers, a Stop control, clickable article sources, source excerpts, and TTFT/latency metrics.

Start FastAPI in one terminal, then run the frontend from `Project/frontend/` in another:

```powershell
Copy-Item .env.local.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`. Set `API_BACKEND_URL` in `frontend/.env.local` if FastAPI is not at `http://localhost:8000`.

## Quality checks and CI (Session 6)

Install the lightweight test dependencies (no Transformer weights, Qdrant server, PostgreSQL server, or paid LLM API is needed for the test suite):

```powershell
python -m pip install -r requirements-test.txt
ruff check .
ruff format --check .
python -m mypy app --ignore-missing-imports --follow-imports=skip
python -m pytest -v
```

The GitHub Actions workflow at `.github/workflows/ci.yml` runs lint, formatting, Mypy, and the offline tests on pushes to `main`/`develop` and pull requests to `main`.

## Démarrage des services de données

Depuis `Project/`, après vérification de la configuration locale :

```bash
docker compose up -d
```

Qdrant expose son API sur `localhost:6333` et PostgreSQL sur le port défini par `POSTGRES_PORT` (5432 par défaut). Les valeurs du fichier `.env` restent locales et ne doivent pas être partagées.

## Ingestion et recherche (Session 2)

Installer les dépendances Python depuis un environnement virtuel, puis démarrer les services :

```bash
python -m pip install -r requirements.txt
docker compose up -d
python scripts/ingest.py
python scripts/search_test.py --query "ما هو تعريف الشركة حسب مجلة الشركات التجارية؟" --top-k 5
```

L’ingestion conserve les pages et tente de repérer le numéro de l’article dans le texte arabe. Elle découpe par segments page/article (1 800 caractères avec 240 caractères de recouvrement par défaut) et envoie les vecteurs BGE-M3 à Qdrant par lots de 64. Ces tailles sont des paramètres de départ, à comparer avec le benchmark demandé avant la Session 3. Les identifiants de points sont déterministes pour permettre une relance sans créer de doublons.

Pour restreindre la recherche à un article :

```bash
python scripts/search_test.py --query "ما مدة وكالة وكيل الشركة ذات المسؤولية المحدودة؟" --article 112
```

Les commandes de recherche sont des exemples; la pertinence doit être jugée avec les réponses de référence vérifiées.

## Retrieval hybride (Session 3)

Après installation des dépendances compatibles, rebuild the index so the section metadata distinguishes page 1's issuing law from the Code itself:

```powershell
$env:MODEL_CACHE_DIR = "E:\AI-Cache\huggingface"
python scripts/ingest.py --recreate-collection
python scripts/rag_demo.py --query "ما هو تعريف الشركة حسب مجلة الشركات التجارية؟"
python scripts/evaluate_retrieval.py --no-reranker
```

`--recreate-collection` deletes only the selected Qdrant collection before rebuilding it. Run that option only when you intend to replace its indexed data. The 15-record golden file is copied from the supplied CSV and remains marked for human validation; do not report evaluation scores until it has been reviewed.

The hybrid demo accepts `--fused-limit 10` to compare a smaller reranker candidate pool with the required Top‑20 configuration. The Cross-Encoder defaults to 384 input tokens and batches of 8; set `BGE_DEVICE=cuda` in PowerShell for a GPU run when CUDA is available.


![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)

## État Session 1

- [x] Source initiale identifiée
- [x] Cadrage du cas d’usage et du périmètre initial
- [x] Backlog MoSCoW initial
- [ ] Dépôt Git distant créé/confirmé par l’équipe
- [ ] Choix vectoriel et architecture validés par l’équipe
- [ ] Jeu de questions de référence préparé pour la Session 2/3
- [x] Script d’ingestion PDF et recherche Top-k ajoutés
- [x] Qdrant/PostgreSQL localement actifs; conflit de nom évite de recréer le Qdrant existant
- [x] BGE-M3 loaded and initial collection indexed
- [ ] Benchmark de deux configurations de chunking sur 10 questions réalisé
- [x] Dense + BM25 + RRF + Cross-Encoder pipeline implemented
- [ ] Reindex with issuing-law/code section metadata
- [ ] Human validation and retrieval metrics on golden questions
- [ ] Ragas metrics after configuring a generator and evaluator

