# Fiche d’évaluation MLOps — TunCase (Session 3)

## 1. Configuration

- **Corpus :** Code des sociétés commerciales arabe, PDF de 104 pages.
- **Questions de référence disponibles :** 31 dans le CSV source; 15 sont incluses dans `data/benchmark_golden.json`.
- **Validation humaine :** Mohamed Amine a vérifié les numéros attendus et réponses de référence des 15 questions contre le PDF. Statut : validé par utilisateur.
- **Embedding :** `BAAI/bge-m3` (1 024 dimensions).
- **Vector DB :** Qdrant, distance Cosine.
- **Recherche :** Qdrant dense + BM25 arabe + RRF (`k=60`) + Cross-Encoder multilingue `BAAI/bge-reranker-v2-m3`.
- **LLM générateur :** Ollama local, essais avec `granite4.1:3b`, `qwen3:8b` et `qwen3.5:2b`.
- **LLM judge :** `granite4.1:3b`; embeddings Answer Relevancy via `nomic-embed-text`.

## 2. État de la comparaison retrieval

Évaluations sur les 15 questions validées avec `scripts/evaluate_retrieval.py`, Recall@5 et MRR au niveau du numéro d’article :

| Variante | Recall@5 | MRR rapporté |
| --- | ---: | ---: |
| Dense, questions originales | 0,933 (14/15) | 0,823 |
| RRF 1:1 sans reranker, questions originales | 0,867 (13/15) | 0,706 en sortie top 5 |
| RRF 2:1 sans reranker, questions originales | 0,867 (13/15) | 0,744 en sortie top 5 |
| RRF 1:1 sans reranker, deux requêtes reformulées | 1,000 (15/15) | 0,752 |
| RRF + Cross-Encoder, questions originales | 0,933 (14/15) | 0,883 |

Avec les deux variantes de recherche de `data/query_rewrite_experiment.json`, la récupération a atteint **15/15 articles dans le Top-5**, sans Cross-Encoder. La latence moyenne rapportée était **67,10 ms/question**. Q01 a donné dense rank 1 et RRF rank 2; Q10 a donné dense rank 4 et RRF rank 5. Cette mesure est une expérience ciblée : deux formulations alternatives ont été choisies manuellement après inspection des échecs. Elle ne prouve pas encore qu’une reformulation automatique fonctionnera sur des questions inédites.

Les mesures précédentes sans reranker étaient 0,867 Recall@5 avec poids 1:1 et 2:1; Q01 et Q10 étaient alors au rang RRF 11, respectivement 11. Avec les poids 2:1, ils ont bougé aux rangs 9 et 10, sans entrer dans le Top-5.

**Attention à MRR :** le script calcule le MRR RRF sur toute la liste fusionnée (jusqu’à 20 candidats) et le MRR final sur les cinq résultats finaux. La ligne RRF 1:1 avec questions originales utilise le MRR de sortie top 5 (0,706), pas le MRR de la liste complète (0,718). Pour la variante avec reformulations, toutes les bonnes réponses sont dans le Top-5, donc les deux profondeurs donnent ici le même MRR (0,752).

## 3. Métriques de génération

| Mesure | Cible du projet | Résultat | État |
| --- | ---: | ---: | --- |
| Faithfulness (Ragas) | ≥ 0,85 | 1,000 sur 3 questions | Préliminaire; Qwen3:8b, RRF 2:1, 2 contextes |
| Answer Relevance (Ragas) | ≥ 0,80 | 0,383 sur 3 questions | Sous la cible; Qwen3:8b, RRF 2:1, 2 contextes |
| Context Recall (Ragas) | ≥ 0,80 | 1,000 sur 3 questions | Préliminaire; essai à 2 contextes |
| Recall@5 articles | ≥ 0,85 | 1,000 avec deux reformulations manuelles | Mesuré, expérience ciblée |
| Latence retrieval | À établir | 67,10 ms/question, sans reranker | Mesure initiale, à répéter |

## 4. Latence

`HybridRAGEngine.search()` expose les durées dense, sparse, RRF et reranking. Le temps d’encodage est inclus dans `dense_total`. Le Cross-Encoder a été utilisé sur CUDA et prenait environ 60,6 secondes/question dans une première évaluation; sans Cross-Encoder, la mesure avec les deux requêtes reformulées était 67,10 ms/question. Les versions exactes, le matériel, la taille du corpus et l’état chaud/froid du cache restent à consigner. Il faut refaire plusieurs passages pour caractériser la latence. La latence LLM/TTFT reste non mesurée tant qu’un générateur n’est pas intégré.

## 5. Points d’attention

- L’article 2 du texte promulguant le code (page 1) et l’article 2 du Code (page 2) sont deux sources différentes; `document_section=issuing_law|code` les sépare.
- Deux formulations ont été ajustées manuellement pour Q01 et Q10; ne pas présenter cette expérience comme une reformulation automatique déjà implémentée.
- Les métriques Ragas demandent des réponses générées et un judge; ne pas déduire ces scores des seules mesures de retrieval.

## 6. Expérience de reformulation de requêtes

Le benchmark conserve les questions canoniques et réponses validées. Les variantes servant à la recherche sont séparées dans `data/query_rewrite_experiment.json` :

| Question | Formulation recherche | Rang Dense | Rang RRF |
| --- | --- | ---: | ---: |
| Q01, article 2 | ما المقصود بالشركة؟ | 1 | 2 |
| Q10, article 100 | ما شروط عدم تعيين مقدر الحصص العينية في شركة ذات مسؤولية محدودة؟ | 4 | 5 |

Commande pour reproduire l’expérience sans reranker :

```powershell
python scripts/evaluate_retrieval.py --no-reranker --query-overrides data/query_rewrite_experiment.json
```

## 7. Évaluations Ragas locales (3 questions)

Modèles : `granite4.1:3b` pour génération et jugement; `nomic-embed-text` pour embeddings de Answer Relevancy. Résultats enregistrés dans `data/ragas_scores.json` :

| Métrique | Moyenne | Questions |
| --- | ---: | ---: |
| Faithfulness | 0,833 | 3 |
| Answer Relevance | 0,400 | 3 |
| Context Recall | 1,000 | 3 |

Ces scores sont préliminaires et portent sur Q01, Q02 et Q06 seulement. Le deuxième essai a limité à deux les passages fournis au générateur; ses réponses et scores sont dans `data/ragas_samples_context2.json` et `data/ragas_scores_context2.json`.

| Essai | Générateur | Contextes transmis | Faithfulness moyenne | Answer Relevance moyenne | Context Recall moyen |
| --- | --- | ---: | ---: | ---: | ---: |
| Initial | Granite 4.1 3B | 5 | 0,833 | 0,400 | 1,000 |
| Contextes limités | Granite 4.1 3B | 2 | 0,917 | 0,257 | 1,000 |
| Comparaison modèle | Qwen3 8B | 2 | 0,667 | 0,381 | 1,000 |
| Qwen3 avec poids dense 2:1 | Qwen3 8B | 2 | 1,000 | 0,383 | 1,000 |
| Qwen3.5 2B avec poids dense 2:1 | Qwen3.5 2B | 2 | 0,750 | 0,255 | 1,000 |

La réduction à deux contextes n’a pas corrigé les réponses Granite : Q02 interprète encore mal l’exception de l’article 5 et Q06 refuse encore de répondre malgré la présence de l’article 23. Le score Faithfulness de Q02 est passé à 1,0, mais sa réponse reste incorrecte : le taux de 10 % qu’elle cite figure dans le contexte de l’article 467, sans répondre à la question sur la contribution en travail. Faithfulness mesure ici l’appui des affirmations sur l’ensemble du contexte fourni, pas si la bonne règle a été sélectionnée. La réponse de refus à Q06 obtient une Answer Relevance de 0,0. Qwen3:8b répond correctement à Q06 et garde Q01 correct, mais avec RRF 1:1 ajoute encore à Q02 la règle étrangère de 10 %; le judge lui attribue alors Faithfulness 0,0. Avec un poids dense 2:1, l’article 5 arrive avant l’article 467 et Qwen3 répond correctement aux trois questions. Answer Relevance reste basse (0,383).

Le nouvel essai avec `qwen3.5:2b`, deux contextes et les poids Dense:BM25 de 2:1 obtient Faithfulness 0,750, Answer Relevance 0,255 et Context Recall 1,000. Q01 reprend correctement la définition de l’article 2. Q02 ajoute une règle sans rapport sur le seuil de 10 %, et Q06 inclut une phrase de refus qui contredit sa réponse correcte tirée de l’article 23; ces deux défauts expliquent pourquoi le score moyen de fidélité et de pertinence est inférieur à celui de Qwen3:8b avec les mêmes réglages. Les sorties sont dans `data/ragas_samples_qwen35_2b.json` et `data/ragas_scores_qwen35_2b.json`. Cet essai sur trois questions ne justifie pas de remplacer Qwen3:8b par Qwen3.5:2b pour les réponses du PoC.

Ces scores portent sur trois questions seulement. Le juge est lui-même un petit modèle local; ses valeurs ne remplacent pas la vérification humaine. Qwen3:8b avec poids dense 2:1 fournit des réponses conformes aux références sur ces trois questions, mais Answer Relevance reste sous la cible. Qwen3.5:2b obtient de moins bons scores et présente deux défauts visibles dans ses réponses. La configuration Qwen3:8b est plus prometteuse pour le PoC, mais les résultats restent un pilote limité, pas une validation générale.

## 8. Exemple de démonstration pour le Flash-Audit H3

Question Q08 : « هل يمكن لدائن شركة المفاوضة مطالبة الشريك مباشرة بالدين؟ » (article attendu : 55).

| Étape | Premier article | Rang de l’article 55 |
| --- | ---: | ---: |
| Dense | 54 | 2 |
| BM25 | 55 | 1 |
| RRF | 55 | 1 |
| Cross-Encoder | 55 | 1 |

Le résultat Dense place d’abord l’article 54, qui présente la responsabilité générale des associés. L’article 55, qui répond directement au délai de quinze jours après mise en demeure et au délai d’action de trois ans, est deuxième. BM25 et RRF le placent en tête, puis le Cross-Encoder le maintient au premier rang (score affiché : 0,9903). Avec les 20 candidats RRF demandés, la latence Cross-Encoder est de 66 729 ms (contre 32 893 ms avec Top-10 dans un essai antérieur). Cette question illustre la correction du premier résultat Dense par la recherche hybride; le reranker confirme ensuite l’article pertinent, sans le déplacer par rapport à RRF.
