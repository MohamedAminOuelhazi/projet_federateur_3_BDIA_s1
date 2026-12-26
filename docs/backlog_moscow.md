# Backlog MoSCoW — TunCase

Backlog initial aligné sur les séances du projet. Les critères sont à démontrer; ils ne décrivent pas des fonctionnalités déjà terminées.

## Must Have

| ID | User story | Critère d’acceptation | Séance |
| --- | --- | --- | --- |
| M1 | En tant qu’utilisateur, je veux retrouver des articles pertinents à partir d’une question en arabe afin d’éviter une recherche manuelle dans tout le code. | Corpus extrait et indexé; résultats contenant texte, page et numéro d’article quand détectable. | S2 |
| M2 | En tant que système RAG, je veux combiner recherche sémantique et BM25 afin de couvrir paraphrases et termes juridiques précis. | Retrieval dense et lexical comparé; fusion RRF documentée et testée. | S3 |
| M3 | En tant qu’utilisateur, je veux des réponses reliées à leurs sources afin de vérifier le fondement de chaque réponse. | Réponse accompagnée de références d’articles/pages et extraits consultables; abstention si contexte insuffisant. | S3–S5 |
| M4 | En tant que client, je veux une API validée et asynchrone afin d’interroger le moteur de façon fiable. | Endpoints FastAPI, DTOs Pydantic v2, validation des entrées et documentation OpenAPI. | S4 |
| M5 | En tant qu’utilisateur, je veux voir la réponse progressivement et inspecter les sources. | Flux SSE affichant tokens/statuts; interface avec citations et vue du chunk source. | S4–S5 |
| M6 | En tant qu’équipe, nous voulons mesurer la qualité du moteur pour suivre les erreurs. | Jeu de questions annotées, mesures Recall@k et métriques de génération; baseline et limites documentées. | S3, S6 |
| M7 | En tant qu’équipe, nous voulons éviter les régressions sans appeler un LLM payant dans les tests. | Tests unitaires et d’API avec mocks; CI Ruff et Pytest configurée. | S6 |
| M8 | En tant qu’équipe, nous voulons lancer les services de données localement de façon répétable. | Qdrant et PostgreSQL démarrent par Compose avec volumes et healthchecks; configuration secrète hors Git. | S2, S7 |

## Should Have

| ID | User story | Critère d’acceptation | Séance |
| --- | --- | --- | --- |
| S1 | En tant qu’équipe, nous voulons connaître la latence de chaque étape pour cibler les lenteurs. | Mesures séparées extraction/embedding, retrieval, reranking et génération sur un scénario documenté. | S3–S4 |
| S2 | En tant qu’utilisateur, je veux comprendre la date et la portée des sources consultées. | Métadonnées d’édition/version visibles et notice de portée dans l’interface. | S1–S5 |
| S3 | En tant qu’équipe, nous voulons tracer les requêtes pour diagnostiquer les erreurs. | Tracing Langfuse ou OpenTelemetry sans journaliser de secrets. | S3–S4 |
| S4 | En tant qu’utilisateur, je veux poser une question en français sur un corpus arabe si la qualité le permet. | Support activé seulement après évaluation dédiée des questions françaises et résultats arabes. | S3–S5 |

## Could Have

| ID | User story | Critère d’acceptation | Séance |
| --- | --- | --- | --- |
| C1 | En tant qu’utilisateur, je veux rechercher dans des décisions de jurisprudence commerciale. | Corpus de décisions autorisé et versionné, métadonnées de juridiction/date/numéro, évaluations dédiées. | Après extension corpus |
| C2 | En tant qu’équipe, nous voulons déployer horizontalement. | Manifests Kubernetes avec probes et configuration séparée. | S7 |
| C3 | En tant qu’utilisateur, je veux filtrer par type de société, chapitre ou période. | Filtres appuyés par métadonnées réellement présentes dans le corpus. | S2–S5 |

## Won’t Have pour le MVP

- Affirmer que le corpus initial contient de la jurisprudence : il contient le code fourni, pas un ensemble de décisions judiciaires identifié.
- Présenter le système comme substitut à un juriste ou comme confirmation automatique du droit en vigueur.
- Entraîner un grand modèle de langage depuis zéro.
- Couvrir toutes les langues et tous les textes juridiques tunisiens sans corpus ni évaluation correspondants.

