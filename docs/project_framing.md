# Fiche de cadrage — TunCase

## 1. Identité

- **Projet :** TunCase — Assistant RAG en droit commercial tunisien
- **Équipe :** Mohamed Amine Ouelhazi, Samer Soltani, Sirine Rahal
- **Dépôt :** à renseigner lorsque le dépôt distant de l’équipe est confirmé
- **Branche principale :** `main` (à configurer dans le dépôt Git)

## 2. Problème métier

### Persona initial

Juriste d’entreprise, étudiant en droit ou entrepreneur qui doit retrouver rapidement les dispositions pertinentes du droit tunisien des sociétés.

### Douleur

Le lecteur doit parcourir un texte législatif arabe long, repérer les articles pertinents et vérifier le contexte des références. Une recherche par mot-clé seule peut manquer les formulations équivalentes, les questions exprimées autrement que le texte et les liens entre une question et plusieurs dispositions.

### Proposition de valeur

Permettre de poser une question en langage naturel sur le corpus fourni et de recevoir une réponse concise, en arabe dans la première version, accompagnée des extraits et références d’articles/pages utilisés. Si les sources retrouvées ne suffisent pas, l’assistant doit le signaler.

## 3. Périmètre et corpus

- **Sujet général visé :** droit commercial tunisien.
- **Périmètre de la première version :** recherche dans le *Code des sociétés commerciales arabe* fourni.
- **Source :** `data/raw/Code des sociétés commerciales arabe.pdf`.
- **Format et taille :** PDF arabe de 104 pages avec texte extractible.
- **Extension envisagée :** jurisprudence commerciale tunisienne, après identification et ajout de décisions réutilisables. Aucune jurisprudence n’est incluse dans le corpus initial connu.
- **Limite temporelle :** le document contient le texte du code et des mentions de modifications. Il faut identifier précisément l’édition et vérifier le droit en vigueur avant toute affirmation d’actualité juridique.
- **Volumétrie initiale :** un document, à mesurer en pages, articles et chunks après extraction.
- **Volumétrie cible :** à établir lorsque les sources supplémentaires et l’objectif de charge seront définis.
- **Mise à jour :** corpus initial statique; procédure de versionnement à définir lors de l’ajout de nouvelles éditions ou décisions.

## 4. Architecture envisagée

1. Extraire le texte du PDF en conservant les pages et la structure des articles.
2. Découper par article/section lorsque possible; utiliser des sous-chunks avec recouvrement pour les articles longs.
3. Conserver comme métadonnées `document_id`, `page`, `article_number`, `section`, `language`, `edition` et `content`.
4. Générer des embeddings avec BGE-M3 et indexer dans Qdrant.
5. Combiner retrieval dense et BM25 par RRF; reranker les candidats avec un Cross-Encoder.
6. Générer une réponse à partir des passages retenus et renvoyer citations et scores via FastAPI/SSE.
7. Évaluer retrieval et génération sur des questions annotées; ne pas confondre pertinence du retrieval avec exactitude juridique.

**Choix provisoires :** Qdrant pour la base vectorielle; BGE-M3 comme embedding initial; BM25 + RRF pour l’hybride; modèle de reranking à sélectionner/valider; fournisseur LLM à confirmer selon accès, coût, qualité arabe et confidentialité.

## 5. Objectifs mesurables

| Indicateur | Cible initiale | Méthode |
| --- | ---: | --- |
| Recall@5 | ≥ 0,85 | Questions avec articles pertinents annotés |
| Faithfulness | ≥ 0,85 | Évaluation Ragas et revue d’échantillons |
| Answer Relevance | ≥ 0,80 | Évaluation sur jeu de référence |
| TTFT | < 800 ms visé | Mesure de bout en bout sur configuration déclarée |
| Couverture de citation | 100 % des réponses substantielles | Vérifier article/page pour chaque réponse issue du corpus |

Les objectifs restent à mesurer et pourront être adaptés à la baseline, à la langue, au modèle et au matériel choisis.

## 6. Risques et garde-fous

- **Corpus incomplet ou ancien :** afficher l’identification/version du document et éviter de prétendre vérifier le droit en vigueur.
- **Confusion loi/jurisprudence :** annoncer clairement que la première version interroge le code fourni; ajouter les décisions séparément avec leurs propres métadonnées.
- **Mauvaise extraction de l’arabe ou des numéros d’article :** contrôler manuellement des pages et articles échantillonnés; garder la page source.
- **Hallucination :** contraindre la génération au contexte retrouvé et signaler explicitement les cas sans preuve suffisante.
- **Citations erronées :** n’émettre que les références provenant des métadonnées indexées; auditer les citations sur un corpus d’essai.
- **Confidentialité et secrets :** ne pas ajouter de documents sensibles sans autorisation; garder secrets et `.env` hors Git.

## 7. Répartition initiale proposée

| Membre | Responsabilité de départ |
| --- | --- |
| Mohamed Amine Ouelhazi | Cadrage métier, corpus et validation de contenu |
| Samer Soltani | Ingestion, indexation et backend |
| Sirine Rahal | Interface, citations et qualité/évaluation |

Répartition indicative, à confirmer par le groupe selon les compétences et disponibilités.

