# Benchmark supervisé B2 — validation croisée sur le développement

## Périmètre et provenance

La mission du 10 décembre 2026 autorise la campagne de développement avec les
paramètres de Phase A. Elle valide opérationnellement les 100 000 lignes de
développement, CategoricalNB et le budget de recherche, sans établir leur
optimalité ; les 20 000 lignes de test restent réservées. Les documents figés
conservent leurs mentions historiques ; ils n'ont pas été réécrits.

Le code de la campagne est celui du commit
`60bdbd39fc3ec2ded787b791056ef788627894f4`.
Avant son lancement, la [CI de gel B1](https://github.com/Alessandro-Daouk/Black-Jack-RL/actions/runs/48540042484)
a réussi sous Ubuntu et Windows : 238 tests, Ruff et les deux démonstrations.

Le rapport complet est conservé dans
[`benchmark.json`](../results/7_conformite_supervisee/b2_developpement/benchmark.json),
avec son empreinte de fichier dans
[`benchmark.sha256`](../results/7_conformite_supervisee/b2_developpement/benchmark.sha256).
Le rapport contient le protocole intégral, sa version et ses empreintes, le
commit, l'empreinte du module, les versions numériques, les avertissements,
les scores par pli, les durées, les paramètres et les sélections.

## Méthode préspécifiée

Les 100 000 observations proviennent de `src.shoe.game.dealer_dataset`, avec la
graine 2026120701. Chaque observation simule indépendamment un sabot partiellement
consommé d'un jeu de 52 cartes. Les onze variables sont la carte visible du
croupier et les dix effectifs de cartes non vues. La cible prend six valeurs :
17, 18, 19, 20, 21 et 22 (dépassement de 21).

La validation utilise cinq plis stratifiés mélangés, graine 2026120703. Les mêmes
indices servent aux quatre familles, avec transformations déterministes et
apprentissage exclusivement sur la partie entraînement de chaque pli :

- baseline : proportions globales des classes du pli d'entraînement ;
- CategoricalNB : catégories discrètes, domaines légaux fixés, alpha=1 ;
- régression logistique : interactions entre carte visible et composition,
  C dans {0.01, 0.1, 1, 10, 100} ;
- gradient boosting : max_iter dans {20, 60, 120}, max_leaf_nodes dans {15, 31},
  l2_regularization dans {0, 1}, les autres paramètres restant figés.

Cela représente 19 configurations et 95 ajustements CV. `refit=False`,
`n_jobs=1` et un thread de calcul sont imposés. Aucun estimateur final n'est
réajusté ou sauvegardé par cette commande.

La métrique principale est la log-loss moyenne de validation, plus faible étant
meilleure. Pour chaque sélection, on prend tous les candidats dont la perte est
au plus L_min + 1e-12, puis l'ordre déterministe du protocole. Cette tolérance
est numérique ; elle ne constitue pas un seuil de significativité statistique.
Le gagnant global inclut la baseline ; le modèle SHAP est choisi séparément
parmi les trois familles classiques. L'ordre des candidats est testé par
permutation, sans utiliser `GridSearchCV.best_index_` comme décision finale.

## Résultats effectivement obtenus

Une seule campagne complète a été exécutée. Les 19 configurations sont présentes
et uniques, avec 95 scores de validation et 95 scores d'entraînement, soit les
95 ajustements prévus. La durée du moteur de recherche est de **612,927 secondes**
(environ 10 min 13 s), hors génération et archivage. Les temps dépendent du
matériel et ne sont pas un critère de sélection.

Les quatre représentants ont les performances CV suivantes ; les nombres après
± sont les écarts-types descriptifs des cinq plis, et non des incertitudes sur
la moyenne :

- **Régression logistique, C=10** : validation **1,635504 ± 0,001519** ;
  entraînement 1,629235 ; fit moyen par pli 28,281 s.
- **Gradient boosting, max_iter=60, max_leaf_nodes=15, l2_regularization=1** :
  validation **1,640996 ± 0,000979** ; entraînement 1,620583 ; fit moyen 1,446 s.
- **CategoricalNB, alpha=1** : validation **1,654147 ± 0,001352** ;
  entraînement 1,650429 ; fit moyen 0,0353 s.
- **Baseline prior** : validation **1,744499 ± 0,000014** ;
  entraînement 1,744499 ; fit moyen 0,00727 s.

Le **gagnant global est la régression logistique C=10**. Le **modèle classique
retenu pour une future analyse SHAP est également cette régression**. Il s'agit
de la configuration sélectionnée en CV, pas encore d'un modèle définitif ajusté
sur les 100 000 lignes. Aucun fichier de modèle n'est créé par B2.

La différence de log-loss CV entre le meilleur boosting et la logistique vaut
0,005492 ; celle entre la baseline et la logistique vaut 0,108994. Ces différences
observées ne sont pas des preuves de significativité ni des résultats sur le
test final.

La meilleure configuration logistique devance C=100 de 0,0003262613 ; le meilleur
boosting devance son deuxième candidat de 0,0001880324. Ces écarts sont supérieurs
à 1e-12 : le départage numérique ne change pas les minima sélectionnés ici.
Le recalcul des sélections après inversion et rotation des 19 candidats donne
les mêmes représentants et les mêmes deux gagnants.

### Bords de grille et diagnostic train/validation

Le gagnant global C=10 est à l'intérieur de sa grille. Le représentant boosting
est au **bord inférieur pour max_leaf_nodes=15** et au **bord supérieur pour
l2_regularization=1** ; max_iter=60 est intérieur. Cela limite les conclusions
sur le meilleur boosting possible. Aucune valeur supplémentaire n'a été testée
après consultation des scores.

L'écart validation moins entraînement du représentant logistique est de 0,006269,
contre 0,020413 pour le boosting retenu. Parmi les configurations plus complexes,
le boosting (120 itérations, 31 feuilles, l2=0) atteint 1,554599 à l'entraînement
mais 1,643605 en validation, moins bien que le représentant retenu. Ce résultat
est compatible avec une tendance au surapprentissage de ces arbres plus
complexes. Il ne prouve pas l'absence de surapprentissage du modèle sélectionné.

### Contrôles de l'exécution

- Les SHA256 du développement et des plis correspondent exactement au profil
  de Phase A. Les données de test n'ont été ni générées ni consultées.
- Le protocole est identique octet par octet à la référence indépendante ;
  les sources et versions installées ont été vérifiées avant génération/CV.
- Aucun `ConvergenceWarning` n'a été émis. Un `EncodingWarning` de
  `threadpoolctl.py:1168` concernant la lecture de `/proc/self/maps` a été capturé
  au début de la recherche baseline. C'est un avertissement de la bibliothèque
  d'inspection des threads, pas une alerte de convergence d'un modèle.
- L'archive a passé la relecture et la validation complète : configurations,
  scores, statistiques, durées, sélections et empreintes. Son SHA256 de fichier
  est `79557dc29657926fa1992b539a1cd824d0b4e601a352a14b371994ba5802b4fb`.
- Python 3.12.7, NumPy 2.5.4, scikit-learn 1.9.1, SciPy 1.18.1, joblib 1.6.0
  et threadpoolctl 3.7.0 constituent l'environnement numérique archivé.

Les contrôles de l'archive sont reproductibles sans simulation ni entraînement :

```bash
uv run --locked pytest -q tests/supervised/test_benchmark_archive.py
```

La campagne n'est pas réexécutée par la CI : les résultats sont contrôlés en
lecture seule. Les autres tests restent les tests techniques et historiques du
projet ; ils ne constituent pas une seconde campagne B2.
Après la campagne, Ruff et la suite locale complète ont réussi : **240 tests**,
dont les deux contrôles de l'archive réelle. La matrice CI Ubuntu/Windows du
commit B2 assure la vérification sur les deux plateformes.

## Portée et limites

Ces scores servent à sélectionner les configurations. Ils ne constituent pas
une évaluation indépendante finale, car les mêmes plis interviennent dans la
recherche et le choix des meilleurs candidats. Leur écart-type décrit les cinq
scores ; il n'est pas un intervalle de confiance, les trains des plis se recouvrant.

Les écarts train/validation peuvent signaler une sensibilité au surapprentissage,
mais ne prouvent ni son absence ni les performances futures. Un meilleur score
CV ne suffit pas à démontrer une supériorité statistique ou une rentabilité au
Blackjack : la cible est l'issue du croupier, pas le rendement d'une politique RL.

Les tailles 100 000/20 000 sont pragmatiques : aucune analyse de puissance ne
démontre qu'elles départagent de très faibles différences. CategoricalNB suppose
une indépendance conditionnelle approximative, alors que les comptes du sabot
sont liés. Alpha=1 et les grilles ne sont pas prouvés optimaux. Une sélection
en bord de grille doit être signalée sans étendre la recherche après coup.

La généralisation est limitée à la distribution simulée : un jeu, tirage sans
remise, règles du générateur et compositions observables. Elle ne s'étend pas
automatiquement aux casinos, aux autres règles, aux sabots multijeux ou aux
trajectoires d'une politique particulière.

Le test réservé de 20 000 observations n'entre pas dans B2. Le prochain jalon
est décrit dans [`jalon_apres_b2.md`](jalon_apres_b2.md), sans autorisation de
l'exécuter ici. Les auteurs doivent encore définir les conditions de
réutilisation des artefacts ; MIT pour le code ne les établit pas automatiquement.
