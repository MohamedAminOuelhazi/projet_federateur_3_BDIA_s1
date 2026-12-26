# Session 2 — Ingestion et base vectorielle

## Source

`data/raw/Code des sociétés commerciales arabe.pdf` (104 pages, texte arabe extractible).

## Choix de découpage provisoire

- Extraction avec PyMuPDF, page par page.
- Repérage opportuniste des en-têtes `الفصل N`; le numéro de page est toujours conservé et l’article est `unknown` si sa détection échoue.
- Découpage de segments par page/article à 1 800 caractères avec recouvrement de 240 caractères. Les limites privilégient les paragraphes et fins de phrase.
- Embeddings BGE-M3, dimension lue depuis le modèle, normalisation des vecteurs et distance cosine dans Qdrant.
- Upsert par lots de 64; UUID déterministe à partir de la source, page, article, position et texte du chunk.

Cette première configuration est une baseline. Elle n’est pas encore validée; la consigne demande une comparaison de deux tailles de chunk sur dix questions avant la Session 3.

## Métadonnées Qdrant

`doc_id`, `source`, `page`, `article_number`, `chunk_index`, `category`, `language`, `content`, `char_count`.

## Commandes

```bash
python -m pip install -r requirements.txt
docker compose up -d
python scripts/ingest.py
python scripts/search_test.py --query "ما هي أنواع المساهمات في الشركة، وأيها لا يدخل في رأس المال؟" --top-k 5
```

Options d’ingestion disponibles : `--source`, `--host`, `--port`, `--collection`, `--model`, `--batch-size`, `--chunk-size` et `--overlap`. Les variables d’environnement du `.env` doivent être exportées par le shell si l’environnement ne les charge pas automatiquement.

## Points de contrôle avant de présenter la démo

- La passe `--dry-run` a extrait 104 pages en 456 segments, 469 chunks et repéré 389 numéros d’article distincts; un seul chunk n’a pas de numéro détecté. Cette mesure ne remplace pas l’inspection humaine de l’extraction.
- PostgreSQL et Qdrant étaient déjà actifs localement et en bonne santé. Le lancement Compose standard a rencontré le nom de conteneur Qdrant déjà utilisé; les conteneurs existants ont été laissés en place.
- La collection `tuncase_cases_bge_m3` n’existait pas lors de la vérification.
- Le téléchargement initial de BGE-M3 n’a pas commencé (cache resté vide); la tentative d’indexation a été interrompue avant toute création de collection ou insertion.
- Vérifier dans le dashboard Qdrant que `tuncase_cases_bge_m3` existe et contient des points après une ingestion réussie.
- Examiner les résultats de plusieurs questions, en particulier les références de page/article.
- Échantillonner des pages du début, du milieu et de la fin pour confirmer que l’extraction n’a pas perdu le texte arabe.
- Si la collection ou le modèle change, choisir une nouvelle collection ou traiter explicitement la recréation; le script ne supprime pas automatiquement une collection existante.
- Garder la référence juridique et les réponses hors corpus comme Q30/Q31 pour contrôler l’abstention à la séance suivante.

