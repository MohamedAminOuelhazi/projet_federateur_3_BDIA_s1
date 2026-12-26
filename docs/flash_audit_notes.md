# Notes de démonstration — Flash-Audit H3

## Minute 1 — Recherche hybride

« Notre pipeline lance en parallèle la recherche dense dans Qdrant et la recherche lexicale BM25. RRF combine leurs rangs avec k=60, puis un Cross-Encoder compare la question et chaque passage candidat pour classer les cinq meilleurs. Pour garder cette démonstration courte, la commande affichée envoie les dix premiers candidats RRF au Cross-Encoder (`--fused-limit 10`). »

## Minute 2 — Exemple avant/après

Question : « هل يمكن لدائن شركة المفاوضة مطالبة الشريك مباشرة بالدين؟ »

« La recherche Dense seule place l’article 54 en premier, alors que l’article 55 est deuxième. L’article 54 décrit la responsabilité générale des associés; l’article 55 répond directement à la question avec le délai de quinze jours après mise en demeure et le délai d’action de trois ans. BM25 place l’article 55 premier. RRF le place également premier, et le Cross-Encoder le maintient premier avec un score de 0,9903. »

## Minute 3 — Mesures Ragas et temps

« Sur notre pilote de trois questions (Q01, Q02 et Q06), Qwen3:8b avec un poids RRF dense:BM25 de 2:1 et deux contextes obtient Faithfulness 1,000, Answer Relevance 0,383 et Context Recall 1,000. La pertinence reste sous la cible de 0,80; trois questions constituent un petit pilote. Pour l’exemple Q08 avec les 20 candidats RRF, le Cross-Encoder a pris environ 66,7 secondes sur cette exécution. »

## Minute 4 — Hallucinations et budget de contexte

« Q02 illustre le risque de distraction : avec RRF 1:1, le modèle a cité la règle de 10 % de l’article 467 au lieu de l’exception sur l’apport en travail de l’article 5. En donnant plus de poids au dense, l’article 5 passe en premier et Qwen répond correctement. Nous avons limité le contexte à deux passages pour réduire les distractions et les tokens. La vérification de l’article cité reste nécessaire, car un score Ragas ne garantit pas à lui seul que la bonne règle a été choisie. »

## À vérifier avant la présentation

- Ouvrir la sortie sauvegardée de `rag_demo.py` pour Q08; le Cross-Encoder peut prendre environ 67 secondes avec le Top-20 demandé.
- Présenter les mesures Ragas comme un pilote de trois questions, pas comme une validation globale.
- La sortie Q08 utilise le Top-20 par défaut et respecte le réglage demandé pour le reranker.
