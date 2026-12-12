# InsightOps AI — Une IA qui montre ses preuves


Les organisations veulent utiliser l'IA sur leurs dossiers sensibles (finances, contrats, audits, dossiers publics), mais elles se heurtent à trois blocages :
1. **L'IA peut inventer des chiffres** ou tirer des conclusions fausses avec aplomb.
2. **Les données doivent souvent quitter l'entreprise** vers des serveurs tiers (risque RGPD / AI Act).
3. **On ne sait pas d'où vient la réponse**, ce qui rend toute décision impossible à auditer.

**InsightOps AI** est un prototype qui tourne entièrement en local (sur une machine standard), fait vérifier chaque calcul et chaque règle par un programme classique, et cite la source exacte de chaque affirmation. S'il manque des éléments, il répond explicitement **« preuves insuffisantes »** au lieu de deviner.

---

## Comment ça marche 

Le système sépare deux rôles, comme en comptabilité où la personne qui saisit n'est jamais celle qui contrôle :

| Rôle | En clair | Côté technique |
| :--- | :--- | :--- |
| **Le Détective** | Comprend la question, fouille les tableaux et les documents, et propose des pistes. | Modèle de langage (LLM) open source exécuté localement et interchangeable. |
| **Le Juge** | Refait chaque calcul, vérifie la chronologie, applique les règles des contrats, rejette ce qui ne tient pas et explique pourquoi. | Moteur de vérification déterministe (code classique : même entrée = même résultat). |

L'IA est douée pour lire, chercher et formuler ; elle n'est pas fiable pour compter ni pour appliquer un règlement strict. Un programme classique fait exactement l'inverse. Chacun reste sur son point fort.

---

## Un exemple concret *(scénario illustratif sur données fictives)*

> **Question posée :** « Pourquoi notre taux de performance a-t-il baissé ce trimestre ? Y a-t-il des dossiers non conformes ? »

* **Une IA classique** regarde la moyenne globale qui baisse et répond : *« Les équipes sont moins performantes ce trimestre. »*
* **InsightOps AI** croise les chiffres par zone et montre que **chaque région s'est en réalité améliorée**, mais qu'un afflux de dossiers plus complexes dans une zone précise tire la moyenne globale vers le bas. Il signale aussi **3 dossiers dépassant le plafond prévu au contrat**, avec le renvoi direct vers la ligne exacte de la base de données et le paragraphe exact du PDF.

---

## Où en est le projet

* **Fait et testé :** lecture de tableaux de données et de documents (PDF/Word) avec mémorisation de la page et de la position exacte des extraits, recherche combinée (par sens et par mots-clés exacts), journalisation de chaque action, et accès base de données verrouillé en lecture seule. L'infrastructure actuelle tourne sur un simple ordinateur portable (16 Go de RAM).
* **En cours :** construction du **Juge** (vérification des calculs, des dates, des règles métier et des contradictions entre sources) et mise en place d'un banc d'essai pour comparer plusieurs modèles locaux open source.
* **À venir :** boucle complète d'enquête et d'auto-correction guidée par le Juge, benchmark comparatif chiffré, et interface web d'investigation.
* **Hypothèse à démontrer :** qu'un petit modèle local encadré par le Juge fasse aussi bien — voire mieux — qu'un gros modèle laissé seul, pour une fraction du coût.
  * *Mesures prévues lors du benchmark :* taux d'erreurs de calcul, taux de détection des contradictions, exactitude des citations et temps de réponse en local.

---

## Limites connues

* **Dépendance aux règles définies :** le Juge ne contrôle que les règles qu'on lui fournit. Elles doivent être traduites à partir des contrats ou des règlements, puis validées par un référent métier.
* **Qualité des documents en entrée :** si un PDF scanné ou complexe est mal lu en amont, l'erreur survient avant le Juge. Un mode de lecture renforcé est prévu à la demande, et son taux d'erreur fera partie des mesures du benchmark.
* **Maturité :** il s'agit d'un prototype d'ingénierie en cours de construction sur des jeux de données synthétiques, pas d'un produit déjà déployé en production.

---

## Démarche

Projet conçu et développé seul de bout en bout avec une exigence de production dès le départ (code modulaire, tests automatisés, séparation stricte entre prototype métier et documentation technique). L'architecture détaillée et les choix d'ingénierie sont documentés séparément dans le dépôt.

---

## Mini-glossaire

* **LLM :** programme d'IA capable de comprendre et de générer du texte.
* **On-premise (en local) :** installé directement sur les serveurs de l'entreprise ; aucune donnée ne sort à l'extérieur.
* **Déterministe :** un programme sans part de hasard qui donne toujours exactement le même résultat pour les mêmes données.
* **Hallucination :** situation où une IA invente une information fausse mais formulée de manière convaincante.