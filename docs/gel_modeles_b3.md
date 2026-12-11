# B3 — Réajustement définitif et gel des quatre pipelines

## Périmètre autorisé

La mission du 11 décembre 2026 autorise exactement quatre ajustements sur les
100 000 observations de développement, une sauvegarde et un gel dans Git.
Le test réservé (20 000 observations, graine 2026120702) reste interdit : aucune
génération, consultation, empreinte ou évaluation. Ni SHAP ni RL ne sont exécutés.

Les choix B2 sont conservés sans nouvelle comparaison : baseline `prior`,
CategoricalNB `alpha=1`, régression logistique `C=10` et gradient boosting
`max_iter=60`, `max_leaf_nodes=15`, `l2_regularization=1`.
La logistique reste gagnante globale et retenue pour la future analyse SHAP.
Le boosting reste au bord inférieur de sa grille de feuilles et au bord
supérieur de sa pénalisation ; aucune recherche complémentaire n'est autorisée.

## Références et données

Le module distinct `src/supervised/final_fit.py` vérifie le rapport B2 contre ses
empreintes indépendantes : fichier
`79557dc29657926fa1992b539a1cd824d0b4e601a352a14b371994ba5802b4fb`, rapport interne
`a0677e7cc0467dee0aed11af8e69c304b579ab115f2ece6d7c188a74407ca1a0`.
Il utilise les validateurs B1/B2 sans les modifier. Le code B2 doit correspondre
à `60bdbd39fc3ec2ded787b791056ef788627894f4` et à son empreinte de module.

`load_protocol()`, `verify_sources()` et `prepare_development()` contrôlent les
sources, le protocole et les dépendances puis reconstruisent le développement
avec `dealer_dataset(100000, 2026120701)`. Les onze variables et les six classes
`[17, 18, 19, 20, 21, 22]` sont vérifiées. L'empreinte attendue de X puis y,
int64 little-endian en ordre C, est
`f085e66b8fd2a623229ed0f2809e74e8b9f42f43eb2d6a5734e266d467c803f6`.
Les plis sont vérifiés par la préparation existante mais ne servent à aucun
nouvel ajustement CV. Les anciens modules à une seule variable ne sont pas utilisés.

## Ajustement et sauvegarde

Chaque pipeline B2 est ajusté une seule fois sur toutes les lignes. Les paramètres
fixes sont inchangés : notamment lbfgs, max_iter=5000, tol=1e-8 pour la logistique,
et random_state=2026120704 pour le boosting. Un seul thread de calcul est utilisé.
Toute erreur de convergence interrompt la campagne ; aucune substitution de
configuration ni reprise automatique n'est prévue.

Les sorties sont isolées :

- `models/supervised/b3_final/baseline.joblib`
- `models/supervised/b3_final/categorical_nb.joblib`
- `models/supervised/b3_final/logistic.joblib`
- `models/supervised/b3_final/boosting.joblib`
- `results/7_conformite_supervisee/b3_gel/selection.json` et `selection.sha256`
- `results/7_conformite_supervisee/b3_gel/verification_developpement.npz`
- `results/7_conformite_supervisee/b3_gel/execution.json`

Les pipelines sont sauvegardés avec joblib (compression 3). Chaque empreinte est
calculée après écriture et contrôlée avant rechargement. Les paramètres et les
fonctions de transformation doivent correspondre aux pipelines B2 attendus.

Les contrôles utilisent uniquement 512 lignes déterministes du développement :
indices `linspace(0, 99999, 512, dtype=int64)`. Les probabilités avant/après
rechargement doivent être identiques à atol=1e-12, rtol=0, et les prédictions de
classe identiques. Ordre des classes, forme (512,6), valeurs finies dans [0,1] et
sommes égales à 1 sont vérifiés. Ce petit échantillon et les sorties attendues sont
archivés pour les tests de rechargement, sans sauvegarder les 100 000 lignes.

Ces contrôles sont des tests d'intégrité sur le développement, pas une évaluation
indépendante ni une nouvelle sélection. Aucun score prédictif B3 n'est calculé.

## Manifeste et verrouillage

Le manifeste lie protocole, rapport B2, commit B2, commit de production B3,
empreintes des sources, versions numériques, développement, paramètres complets
des estimateurs, scores CV B2, deux sélections et quatre artefacts. Il contient
les durées, les avertissements, les contrôles de rechargement et les états
explicites de la campagne. Il ne contient pas l'empreinte de son propre commit :
Git identifie le commit qui archive le manifeste et les modèles.

`selection.sha256` contrôle les octets UTF-8/LF du manifeste. La commande de
vérification publique exige en plus que le manifeste, les modèles et l'échantillon
soient identiques à leurs versions commitées dans HEAD. Réécrire simultanément le
manifeste et son fichier SHA256 ne suffit donc pas à contourner le gel. L'historique
Git fournit l'ancrage ; il ne s'agit pas d'une signature cryptographique externe.
Les fichiers joblib sont chargés seulement après ces contrôles de provenance.

Les dossiers doivent être neufs, distincts et non imbriqués dans le dépôt. Un
dossier existant provoque un refus avant génération. Les erreurs sont consignées
dans `execution.json`, avec les familles déjà terminées ; les fichiers partiels
ne sont pas effacés. Aucun redémarrage scientifique silencieux n'est prévu.
Les anciens artefacts de `models/supervised/` ne sont pas écrasés.

## Commandes et validation

L'import et la commande sans option sont descriptifs, sans entraînement :

```bash
uv sync --locked
uv run --locked python -m src.supervised.final_fit
uv run --locked ruff check src tests scripts
uv run --locked pytest -q
```

Après commit du code, arbre suivi propre et CI Ubuntu/Windows validée, une seule
campagne est autorisée :

```bash
uv run --locked python -m src.supervised.final_fit --execute --models-dir models/supervised/b3_final --manifest-dir results/7_conformite_supervisee/b3_gel
```

Après le commit des artefacts, vérification sans générateur ni entraînement :

```bash
uv run --locked python -m src.supervised.final_fit --verify
```

Les tests techniques utilisent 96 lignes artificielles et des dossiers temporaires.
Ils vérifient les paramètres, les quatre appels à fit, les empreintes, les
probabilités, les refus d'altérations et l'arrêt sur non-convergence. Le test
des artefacts publiés est explicitement ignoré dans le premier commit, où ils
n'existent pas encore ; après publication, il les vérifie en lecture seule et
interdit génération et fit. La CI ne réajuste jamais les quatre modèles réels.

## Limites scientifiques et réutilisation

Les performances de référence sont exclusivement les scores CV de B2. Le
réajustement sur tout le développement ne démontre pas une amélioration, une
absence de surapprentissage, une rentabilité RL ou une généralisation au casino.
Les hypothèses du simulateur et les bords de grille du boosting restent des limites.
L'évaluation du test exige une autorisation distincte après gel des artefacts.
Les conditions de réutilisation des données et modèles restent à clarifier par
les auteurs ; aucune licence ne leur est automatiquement attribuée.
