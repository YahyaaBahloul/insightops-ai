# InsightOps AI — Présentation Exécutive (FR)

**Plateforme locale, souveraine et neuro-symbolique d'audit décisionnel et de conformité réglementaire.**

---

## 1. Le Problème : Pourquoi le RAG classique échoue sur les audits critiques

Les organisations publiques et les directions financières disposent déjà de bases SQL, de décrets/contrats PDF et de registres d'entités. Pourtant, lorsqu'on demande à un LLM ou à un système RAG classique d'auditer un dossier critique (conformité d'une subvention publique, plafond contractuel, dérive de marge régionale ou conflit d'intérêts), trois failles structurelles apparaissent :

1. **Aucune garantie arithmétique ou logique :** un LLM devine les calculs et peut écrire des affirmations auto-contradictoires (ex. observer une hausse de `60,0 % → 62,0 %` tout en concluant que la marge a « chuté »).
2. **Anomalies inventées ou manquées :** sans moteur formel, un agent RAG classique produit des diagnostics instables (confondre une contradiction multi-sources avec un simple refus, ou halluciner un paradoxe de Simpson sur un audit de conflit d'intérêts).
3. **Traçabilité incomplète :** une réponse en langage naturel sans lien cryptographique vers la requête SQL exacte (`row_digest`) ou l'empan exact dans le PDF (`page`, `char_start:char_end`) reste inexploitable devant un auditeur ou la Cour des comptes.

---

## 2. L'Architecture « Le Détective & Le Juge »

**InsightOps AI** sépare strictement l'exploration sémantique de la preuve mathématique, le tout **100 % en local** (aucune donnée ne quitte la machine — conçu pour fonctionner sous un plafond strict de **16 Go de RAM unifiée sur Apple Silicon M1**).

| Rôle | Technologie | Responsabilité |
| :--- | :--- | :--- |
| **Le Détective (Couche Neurale)** | LLM local (`qwen3.5:4b`, `Semaphore(1)`, JSON contraint par grammaire) + outils sécurisés (`sqlglot` AST + rôle PostgreSQL lecture seule `insightops_ro`, recherche hybride Qdrant Dense+BM25+RRF, graphe NetworkX) | Planifie les requêtes SQL, retrouve les articles de décrets/contrats, traverse les liens d'entités et propose des faits typés liés à des `EvidenceRef` vérifiés. **N'a jamais le dernier mot sur la validité numérique ou logique.** |
| **Le Juge (Couche Symbolique — 0 appel LLM)** | Python déterministe + **Z3 SMT** (arm64 natif) + **Datalog** point fixe + décomposition **Paradoxe de Simpson** + vérificateur épistémique | Vérifie les identités comptables, décompose effet taux vs effet mix (`rate_effect` / `mix_effect`), contrôle la précédence temporelle (`t_cause <= t_effect`), dérive les conflits d'intérêts et risques chaîne logistique à 3 sauts, extrait un **noyau UNSAT minimal Z3** et détecte les contradictions croisées SQL vs PDF. |
| **Boucle CEGAR bornée** | LangGraph (`max_iterations=3`) + Garde de Couverture Épistémique | Si un outil échoue, sur-filtre une période ou omet une citation, *Le Juge* renvoie un contre-exemple structuré au *Détective* pour auto-correction. S'il manque une pièce (ex. décret absent), le système s'abstient explicitement (`INSUFFICIENT_EVIDENCE`) au lieu d'halluciner `VERIFIED`. |

---

## 3. Résultats Empiriques du Benchmark d'Ablation (Milestone 6)

Nous avons évalué **3 architectures contrôlées** partageant exactement le même modèle local **`qwen3.5:4b`** (`enable_thinking=False`, `num_ctx=8192`) sur **12 scénarios stratifiés** (6 catégories × 2 cas : secteur public et BI entreprise = **36 exécutions réelles**, tracées dans MLflow et isolées dans `insightops_test`).

| Métrique (avec IC de Wilson 95 %) | 1. LLM seul (`llm_only`) | 2. RAG + SQL + KG sans Juge (`rag_sql_no_judge`) | 3. Neuro-Symbolique complet (`neuro_symbolic_full`) |
| :--- | :--- | :--- | :--- |
| **Exactitude du verdict** | 91,7 % (11/12) [64,6 %, 98,5 %] | 91,7 % (11/12) [64,6 %, 98,5 %] | **100,0 % (12/12) [75,8 %, 100,0 %]** |
| **Macro-F1 (4 classes)** | 0,897 | 0,897 | **1,000** |
| **Rappel des anomalies** | 75,0 % (9/12) [46,8 %, 91,1 %] | 75,0 % (9/12) [46,8 %, 91,1 %] | **100,0 % (12/12) [75,8 %, 100,0 %]** |
| **Taux de faux positifs (contrôles sains)** | 0,0 % (0/2) [0,0 %, 65,8 %] | 0,0 % (0/2) [0,0 %, 65,8 %] | **0,0 % (0/2) [0,0 %, 65,8 %]** |
| **Ancrage des citations (vérifié source-valeur)** | 0,0 % (0/30) [0,0 %, 11,4 %] | 90,6 % (29/32) [75,8 %, 96,8 %] | **97,1 % (34/35)** (`100 %` hors abstention : 33/33) |
| **Exactitude d'abstention (`INSUFFICIENT_EVIDENCE`)** | 100,0 % (2/2) | 100,0 % (2/2) | **100,0 % (2/2)** |
| **Latence médiane / P95 (M1 16 Go)** | 29,9 s / 42,8 s | 64,5 s / 89,3 s | 145,2 s / 425,7 s |

### Défaillances concrètes observées sans « Le Juge »

Même avec les exactement mêmes outils SQL, Qdrant et Knowledge Graph, les baselines purement neurales (`qwen3.5:4b`) ont produit des erreurs qualitatives graves qu'un moteur symbolique élimine par construction :

- **Auto-contradiction numérique (`sp_02_commercial_margin`) :** `rag_sql_no_judge` a écrit dans une affirmation citée : *« Enterprise channel margin dropped from 60.0% (Q2) to 62.0% (Q3), while SMB channel margin dropped from 32.0% (Q2) to 37.0% (Q3) »* — inversant le signe mathématique réel.
- **Auto-contradiction logique (`ti_01_freight_margin_inversion`) :** `rag_sql_no_judge` a émis l'affirmation *« Temporal precedence is satisfied (`t_cause <= t_effect`) »* au sein même d'un rapport concluant `REFUTED` pour inversion temporelle.
- **Anomalies fantômes et absence de preuve formelle :** sur l'audit de subvention `pc_01`, `llm_only` a halluciné un `simpsons_paradox` inexistant ; sur le conflit d'intérêts `kg_01`, `rag_sql_no_judge` a également halluciné un `simpsons_paradox` sans aucun tableau de taux. Aucune des deux baselines ne peut produire de preuve formelle `z3_unsat_core` (rappel d'anomalies limité à `9/12` contre `12/12` et zéro anomalie fantôme pour `neuro_symbolic_full`).

---

## 4. Transparence Scientifique & Limites Honnêtes

Pour rester rigoureux face à un jury technique ou une direction data :

1. **Coût en latence sur matériel grand public (Apple M1 passif, 16 Go) :** la boucle multi-étapes *Détective → Juge → Synthèse* consomme environ `2,25×` la latence de `rag_sql_no_judge` (`145,2 s` médiane, `425,7 s` P95 sur une boucle 3 itérations à `~9,3 tok/s`) et `4,85×` celle de `llm_only`. En production serveur GPU, cette latence tombe sous la dizaine de secondes tout en conservant les mêmes preuves déterministes.
2. **Taille d'échantillon stratifié (`N = 12`, `n = 2` par catégorie) :** les intervalles de confiance de Wilson à 95 % restent larges (`[75,8 %, 100,0 %]` pour `12/12` vs `[64,6 %, 98,5 %]` pour `11/12`). Ces résultats constituent une validation mécaniste contrôlée de l'apport du Juge symbolique, et non une généralisation statistique définitive.
3. **Données synthétiques propres :** les schémas SQL et PDF générés sont plus propres que des archives PDF scannées réelles (où le parseur profond lazy `Docling` et le déchargement explicite Ollama `keep_alive=0` prennent le relais).
4. **Ancrage `34/35` (`97,1 %`) sur `neuro_symbolic_full` :** la seule affirmation sans `EvidenceRef` est la méta-phrase d'abstention honnête sur `ie_01` constatant l'absence physique du décret manquant dans l'archive (`33/33 = 100 %` sur les 10 scénarios non-abstention).

Rapport scientifique complet : [`docs/experiments/m6_ablation_report.md`](experiments/m6_ablation_report.md).
