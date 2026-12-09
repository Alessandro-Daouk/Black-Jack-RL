# Protocole du benchmark supervisé — sabot fini

Version `supervise-sabot-fini-v1`, phase A, définie le 7 décembre 2026,
profil vérifié le 8 décembre et règles de sélection finalisées le 9 décembre 2026.

**Statut : Phase A clôturée après validation des corrections ; benchmark non exécuté.**
Seuls un profilage de données et la préparation d'indices de plis ont eu lieu avant
réception de la fin des consignes. Aucune validation croisée avec ajustement ou
évaluation de modèle, aucun GridSearchCV et aucun entraînement n'ont été exécutés.
Le test final n'est pas généré. Aucune nouvelle partition n'est calculée après
réception du complément ; la Phase B attend un signal explicite de démarrage.

Le contrôle initial donne la branche `main`, un répertoire Git propre et le commit
`4367b7346e265cc459e7231ddcb6dd24d22df5f9`, exactement celui de l'audit.
Le tag `avant-consignes-de-Kheireddin-Kadri` conserve cette référence. Les ajouts
initiaux de phase A ont été publiés au commit `463eafc` ; ils ne changent ni les
modèles livrés ni les campagnes 1 à 6.
La fin des consignes, reçue ensuite, a été intégrée : seuls les trois fichiers
demandés sont livrés. Les README ont été remis à leur contenu historique.

Le [plan JSON](../results/7_conformite_supervisee/protocole.json) propose les paramètres
du futur benchmark et identifie les décisions à valider (§8). L'[audit des données](audit_donnees.md) décrit les
variables, les contrôles réellement effectués et les limites de la simulation.

## 1. Question et population étudiée

Estimer les six probabilités du résultat final du croupier, conditionnellement à sa
carte visible et aux effectifs des cartes non vues dans un jeu de 52 cartes :
`P(Y=k | upcard, unseen_1, …, unseen_10)`, pour `k ∈ {17,18,19,20,21,22}`.
`22` code **BUST**, donc tout total supérieur à 21, et non le seul total 22.
Un blackjack naturel appartient à la classe 21.

Le générateur existant `src.shoe.game.dealer_dataset` est conservé. Chaque ligne
utilise un nouveau mélange, avec un nombre de cartes précédemment vues uniforme
entre 2 et 37. Le croupier tire sans remise et reste sur tout 17, souple compris.
La composition non vue inclut sa carte cachée, sans révéler son identité.

La population cible du benchmark est **celle de ce générateur**, et non la
distribution des états rencontrés par une politique RL en partie. Les différences
avec le jeu persistant sont décrites dans l'audit. Ce benchmark ne démontre à lui
seul ni un gain de l'agent hybride ni un résultat dans un casino réel.

## 2. Données et séparation

| Usage | Taille | Graine | Accès |
|---|---:|---:|---|
| Développement proposé, sélection et validation croisée | 100 000 | 2026120701 | Échantillon déjà profilé ; réutilisation proposée, à valider |
| Test final | 20 000 | 2026120702 | Réservé, non généré |
| Répartition des cinq plis | — | 2026120703 | Construite et vérifiée en phase A |
| Aléa des estimateurs lorsque pertinent | — | 2026120704 | Réservé au futur benchmark |

100 000 observations correspondent au plus grand budget supervisé déjà étudié
en sabot fini : on réutilise cette échelle sans refaire la courbe d'apprentissage.
Les données brutes historiques ont été recherchées en priorité : les archives
inspectées contiennent surtout scores, configurations et modèles, pas les matrices
X/y nécessaires. Le profil de 100 000 lignes avait déjà été calculé avant réception
du complément ; on réutilise ces statistiques sans générer un autre échantillon.
Ce profilage est borné, mais sa taille dépasse ce qui serait nécessaire à un simple
contrôle exploratoire : elle n'est pas présentée comme une exigence académique.
Le choix de 20 000 observations finales vise une précision accrue par rapport aux
anciens tests de 3 000 mains par groupe. Il reste à valider : aucune analyse de
puissance ni mesure de coût du nouveau benchmark ne justifie une taille optimale.

Le développement et le test seront générés par **deux appels indépendants**, avec
deux générateurs pseudo-aléatoires initialisés séparément ; le test ne sera pas un
préfixe du développement. Les quatre graines nouvelles ne figurent pas dans les
sources et archives historiques inspectées ; les familles de graines sont recensées
dans l'audit. Des graines distinctes assurent ici des flux reproductibles séparés,
pas une preuve mathématique d'indépendance des générateurs pseudo-aléatoires.

Le test ne sera ni équilibré ni filtré après sa génération. Un état déjà observé
en développement reste admissible : une nouvelle réalisation aléatoire du même
état est une observation valide de la population étudiée. Dédupliquer ou exiger
des états totalement inconnus changerait la question expérimentale.

## 3. Variables et transformations

Toutes les méthodes classiques reçoivent la même information brute (11 variables),
avec une représentation adaptée. Aucune identité de carte cachée, issue exacte,
variable du joueur ou information postérieure à la décision n'est ajoutée.

| Méthode | Représentation fixée | Paramètres appris par transformation |
|---|---|---|
| Baseline globale | Ignore X ; proportions des six classes | Fréquences de y du train du pli seulement |
| Logistique | `features(X)` existant : 120 interactions carte visible × composition | Aucun |
| HistGradientBoosting | `Boosting._x(X)` existant : carte catégorielle, dix proportions, fraction restante (12 colonnes) | Aucun dans cette fonction ; discrétisation interne apprise par l'estimateur sur le train |
| CategoricalNB | 11 entiers bruts ; carte visible décalée de 1 vers 0 | Aucun pour le décalage ; distributions et a priori appris sur le train |

Les proportions divisent les comptes d'une **même ligne** par leur somme : ce n'est
pas une normalisation apprise sur tout le dataset. Pas de standardisation, imputation,
PCA, sélection de variables ou rééquilibrage dans ce protocole. Les catégories
admissibles viennent des règles du jeu, jamais de l'examen du test.

Les futurs estimateurs seront placés dans des pipelines scikit-learn, transformateur
puis classifieur. Toute transformation apprise ajoutée ultérieurement devra être
ajustée dans le train de chaque pli et entraînera une nouvelle version du protocole.
Le `standardizer()` de `src/shoe/models.py` appartient aux agents RL : il ne doit
pas être réutilisé comme prétraitement global de ce benchmark.

### Pourquoi CategoricalNB ?

La carte visible prend 10 valeurs ; chacun des neuf premiers effectifs prend les
valeurs 0 à 4 ; le dernier prend les valeurs 0 à 16. Ce sont de petits domaines
discrets. On fixe `min_categories=[10,5,5,5,5,5,5,5,5,5,17]`, après décalage de
la carte visible vers 0–9, avec lissage de Laplace `alpha=1`, `fit_prior=True`,
`class_prior=None` et `force_alpha=True`. Ainsi une modalité légale absente du
train d'un pli reste traitable. Ces paramètres correspondent au fonctionnement
documenté de [CategoricalNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.CategoricalNB.html).

Utiliser GaussianNB sur les 120 interactions existantes introduirait beaucoup de
zéros structurels et une hypothèse gaussienne peu naturelle. MultinomialNB sur
les comptes serait possible comme approximation, mais ne représenterait pas
directement la carte visible et ignorerait le tirage sans remise. Le choix catégoriel
évite ces difficultés sans prétendre être exact : il perd l'ordre numérique des
effectifs et suppose leur indépendance conditionnelle à Y. Cette hypothèse est
fausse pour une composition contrainte ; les probabilités peuvent être mal calibrées.
Il s'agit d'une troisième famille, générative probabiliste, à comparer honnêtement.

## 4. Validation croisée commune

Utiliser `StratifiedKFold(n_splits=5, shuffle=True, random_state=2026120703)` sur
le seul développement. Chaque pli contient 80 000 observations d'apprentissage
et 20 000 de validation. Les six classes sont représentées dans chaque partie.
La [stratification](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
maintient approximativement les proportions des classes.

Chaque ligne provient d'un nouveau mélange dans `dealer_dataset` : il n'existe
pas de groupe sabot/session partagé à isoler. Des compositions identiques ne
constituent pas un groupe de dépendance. Pour des trajectoires issues de `Shoe`
ou `play_round`, cette conclusion ne s'appliquerait plus : il faudrait conserver
un identifiant de session/sabot et réviser le protocole avec une CV par groupes.

Matérialiser une fois la liste des couples d'indices `(train, validation)` et la
passer identiquement aux quatre méthodes et à toutes leurs configurations.
L'empreinte du vecteur des numéros de pli, dans l'ordre des lignes originales, est
déjà archivée dans `data_audit.profile.fold_ids_sha256_int64_le_C` du
[plan JSON](../results/7_conformite_supervisee/protocole.json).
Le futur benchmark devra vérifier cette empreinte et celle des données avant de
sauvegarder les indices dans son manifeste de partition.

La baseline est `DummyClassifier(strategy="prior")` : elle retourne toujours les
proportions globales de classes **du train du pli**, sans conditionner sur X. Elle
est réajustée cinq fois. Toutes les classes étant présentes, ses probabilités
sont strictement positives. Les tables historiques `Upcard` et `Table` restent
intactes, mais ne remplacent pas cette baseline explicitement demandée.

## 5. Recherche d'hyperparamètres, non exécutée

Recherche exhaustive `GridSearchCV`, `scoring="neg_log_loss"`, mêmes plis,
`refit=False`, `error_score="raise"`, `n_jobs=1`. Les scores négatifs de scikit-learn
seront convertis en log-loss positive dans les tableaux : **plus faible est meilleur**.
Enregistrer chaque configuration, chaque score de pli, moyenne, écart-type et durée.

| Famille | Paramètres explorés | Configurations | Ajustements CV |
|---|---|---:|---:|
| Logistique multinomiale, régularisation L2 | C = 0,01 ; 0,1 ; 1 ; 10 ; 100 | 5 | 25 |
| HistGradientBoosting | max_iter = 20 ; 60 ; 120 × max_leaf_nodes = 15 ; 31 × l2_regularization = 0 ; 1 | 12 | 60 |
| CategoricalNB | Paramètres de référence ci-dessus | 1 | 5 |
| Baseline globale | Aucun réglage | 1 | 5 |

**Budget : 95 ajustements CV, puis quatre ajustements finaux**, un représentant
par famille sur les 100 000 lignes. Pas de CV imbriquée : le test neuf fournit
l'évaluation finale, tandis que les scores CV utilisés pour sélectionner sont
optimistes et ne doivent pas être présentés comme une performance indépendante.

La logistique conserve `solver="lbfgs"`, `max_iter=5000`, `tol=1e-8`, intercept,
absence de poids de classes et L2 de l'implémentation verrouillée. Sa grille C
est celle du code existant. Toute non-convergence est une erreur à résoudre et
documenter avant l'accès au test, pas un score à ignorer silencieusement.

Le boosting conserve `learning_rate=0.05`, `categorical_features=[0]`,
`min_samples_leaf=20`, `max_bins=255`, pas de profondeur maximale, pas de poids de
classes et `early_stopping=False`. Il reçoit la graine 2026120704. Les essais
historiques retenaient de 6 à 86 itérations (source :
`results/5_sabot_fini/supervised.csv`, 36 ajustements boosting = 9 groupes ×
4 tailles 1000/5000/20000/100000, graines train `120000+10i` et validation
`125000+10i`, i=0…8 ; lecture d'archives, aucun nouvel ajustement).
Les budgets 20, 60 et 120 couvrent
une plage courte, intermédiaire et au-delà de ces choix. Les deux tailles d'arbres
et deux pénalités explorent la capacité et la régularisation avec un coût borné.
Ce n'est pas une garantie d'optimalité. Les durées de ce nouveau benchmark restent
à mesurer ; ne pas confondre nombre d'ajustements et temps garanti.

Ne pas appeler directement les constructeurs historiques `Logistic(X,y,Xv,yv)`
et `Boosting(X,y,Xv,yv)` pour cette CV : ils sélectionnent eux-mêmes C ou le
nombre d'itérations sur une validation externe. Réutiliser leurs transformations
avec des estimateurs à paramètres fixes, pilotés par la recherche CV. Les modules
historiques ne nécessitent aucune modification pour cela.

## 6. Critères, sélection et verrouillage du test

Le critère principal est la **log-loss multiclasse moyenne**, avec logarithme
naturel, ordre des classes `[17,18,19,20,21,22]`, probabilités finies, non négatives
et normalisées. Utiliser `sklearn.metrics.log_loss(..., labels=[17,18,19,20,21,22])`
et le traitement numérique de la version verrouillée. Ne pas ajouter de lissage
postérieur différent selon les modèles pour améliorer artificiellement ce score.

La log-loss évalue la distribution entière et pénalise les erreurs trop certaines.
Ces probabilités servent ensuite à calculer la valeur de STAND, somme pondérée des
récompenses possibles. L'accuracy seule ne mesure pas leur qualité. Une amélioration
de log-loss ne garantit néanmoins pas une amélioration proportionnelle du gain RL.

Les métriques secondaires sont descriptives : accuracy, F1 macro (moyenne des F1
des six classes, même poids par classe, `zero_division=0`), matrices de confusion
en effectifs et normalisées par classe vraie. Pour la calibration finale : six
courbes un-contre-tous, dix intervalles fixes de largeur 0,1 ; intervalles fermés
à gauche et ouverts à droite, sauf le dernier qui inclut 1 ; afficher effectif,
probabilité moyenne et fréquence réelle, omettre les intervalles vides.
Pas de sélection par F1, de recalibration ni de tuning des seuils sur le test.

Retenir d'abord une configuration par famille sur la log-loss CV moyenne, puis
formaliser **deux sélections distinctes**, exclusivement sur ces scores CV et
avant toute consultation du test final :

- **Gagnant global du benchmark** : meilleur des quatre représentants, baseline
  globale comprise.
- **Modèle destiné à SHAP** : meilleur des trois représentants classiques
  (Naive Bayes catégoriel, logistique, gradient boosting), baseline exclue.

Si la baseline gagne, elle conserve ce statut dans les conclusions scientifiques.
Le modèle classique retenu pour SHAP ne doit alors pas être présenté comme supérieur
à la baseline. Si un modèle classique gagne globalement, il est aussi celui retenu
pour SHAP. Cette règle choisit le modèle à interpréter ; elle ne lance pas SHAP.

**Départage commun à chaque sélection** (configuration dans une famille, gagnant
global et modèle destiné à SHAP) : calculer la perte minimale `L_min` dans
l'ensemble de candidats considéré, retenir tous ceux tels que
`L <= L_min + 1e-12`, puis appliquer l'ordre déterministe suivant :

- Entre familles : baseline, Naive Bayes, logistique, boosting ; pour SHAP,
  restreindre cet ordre aux trois familles classiques.
- Dans une grille : ordre numérique lexicographique croissant des tuples
  `C` ou `(max_iter,max_leaf_nodes,l2_regularization)`.

Comparer chaque perte au **minimum de l'ensemble**, jamais successivement à une
perte déjà départagée. La tolérance absolue `1e-12` est une convention numérique,
pas un seuil d'équivalence statistique. La sélection doit être indépendante de
l'ordre d'énumération des configurations par scikit-learn : exploiter explicitement
les pertes et paramètres de `cv_results_`, sans assimiler automatiquement
`best_index_` ou `best_params_` au choix de ce protocole. Conserver `refit=False`.
L'implémentation de cette règle et son test de permutation des candidats seront
réalisés en Phase B, sans exécution dans cette phase documentaire.

Un gagnant situé au bord de la grille sera signalé comme limite, sans extension
automatique de la recherche.

**Séquence obligatoire à implémenter en phase B :**

1. Vérifier les empreintes des données, du protocole, du générateur et des plis.
   Versionner le protocole avant le premier entraînement.
2. Exécuter uniquement sur le développement. Archiver les scores CV complets,
   les paramètres, les avertissements, le gagnant global et le modèle destiné à
   SHAP. La commande de sélection
   ne génère et ne charge jamais de test.
3. Réajuster les quatre représentants choisis sur tout le développement. Enregistrer
   les modèles et leurs SHA256, les deux sélections, le commit de code, les dépendances,
   les transformations et les métriques prévues dans `selection.json`.
4. Seulement après ce verrouillage, une commande distincte d'évaluation vérifie le
   manifeste, génère les 20 000 observations réservées, archive leur empreinte et
   calcule en une campagne les métriques des quatre modèles figés.
5. Publier les résultats, même défavorables. Ne changer aucune des deux sélections sur la base
   du test. Toute amélioration inspirée du test devient exploratoire et demanderait
   un autre test neuf et un nouveau protocole pour une confirmation ultérieure.

Ces protections sont **spécifiées**, pas encore implémentées. Une graine publique n'est pas un test secret ;
la séparation repose sur les commandes distinctes, les manifestes et la traçabilité.

## 7. Traçabilité et livrables de cette phase

Cette phase livre exactement `docs/protocole_conformite.md`, `docs/audit_donnees.md`
et `results/7_conformite_supervisee/protocole.json`. Le JSON inclut le profil
quantitatif déjà calculé sous `data_audit.profile` ; aucune mesure existante n'est
perdue. Aucun nouveau script, test ou fichier README ne fait partie de la livraison.

Source de toutes les statistiques du profil : `src.shoe.game.dealer_dataset` au
commit de référence, n=100 000, graine=2026120701. Les statistiques de partition
ajoutent uniquement la graine 2026120703 ; elles proviennent de la préparation
antérieure des indices, sans ajustement ni évaluation de modèle. Le profil a été
calculé avec Python 3.12.7, NumPy 2.5.4 et scikit-learn 1.9.1 ; ses empreintes de
lignes et de plis ont été reproduites à l'identique le 8 décembre.

Le code de reproduction du profil est documenté dans l'audit (§8), sans créer un
module supplémentaire. Aucune nouvelle simulation, partition, CV ou recherche
n'a été lancée pour intégrer la fin des consignes. L'ancien champ
`data_audit.profile.provenance.protocol_sha256` est conservé comme trace du
protocole avant cette correction ; il ne désigne pas le JSON actuel. L'empreinte
de l'ancien script décrit également l'outil de profilage utilisé à l'époque,
pas un fichier à livrer. En phase B, produire un manifeste actualisé qui calcule
l'empreinte du présent protocole avant le premier entraînement.

Les livrables futurs attendus sont des scores CV par configuration et par pli,
leurs moyennes, dispersions et durées ; un manifeste identifiant séparément le
gagnant global et le modèle destiné à SHAP ; les quatre
représentants ajustés et leurs empreintes ; puis, après verrouillage, les métriques
et figures du test final. **Aucun score, aucun gagnant et aucun gain RL attendu
numériquement ne sont présumés.** Ces résultats ne sont pas produits en phase A.

## 8. Décisions de cadrage et passage à la Phase B

Les exigences reçues imposent les trois familles, la baseline globale, la log-loss,
le test réservé et l'absence d'entraînement dans cette phase. Les choix suivants
sont des choix de cadrage, pas des résultats acquis. La clôture documentaire de
la Phase A ne lance pas la Phase B ; les propositions de tailles, variante et
budget encore signalées dans le JSON seront confirmées lors de son autorisation.
Les règles de sélection ci-dessous ont été explicitement validées le 9 décembre :

1. **Tailles et graines** : réutiliser les 100 000 observations déjà profilées
   comme développement et réserver 20 000 observations finales. Le budget de
   développement s'appuie sur l'historique ; celui du test n'est pas issu d'une
   analyse de puissance. Aucune autre taille n'a été testée dans cette phase.
2. **Variante Naive Bayes** : CategoricalNB, lissage alpha=1, domaines fixés par
   les règles. Le choix est motivé par les types de variables, pas par des scores.
3. **Grilles et coût** : 5 configurations logistiques et 12 de boosting, soit
   95 ajustements CV et 4 réajustements finaux. Les tailles d'arbres et pénalités
   sont des choix raisonnables à coût borné ; leur optimalité n'est pas établie.
4. **Règles de décision validées** : gagnant global sur log-loss CV, baseline
   éligible ; modèle destiné à SHAP sélectionné parmi les trois familles classiques.
   Départage par rapport à `L_min + 1e-12`, indépendant de l'ordre des candidats ;
   évaluation unique des quatre représentants figés.
   La calibration utilise dix intervalles fixes comme diagnostic descriptif.
5. **Réutilisation des artefacts** : faire préciser par les auteurs les conditions
   applicables aux données simulées, poids de modèles, tableaux et figures. Le
   fichier MIT du code ne suffit pas à affirmer explicitement qu'il couvre tous
   ces produits ; voir l'audit. Aucune licence n'est ajoutée ou changée ici.

Après signal explicite de démarrage seulement, la première modification de phase B sera le module
`src/supervised/benchmark.py` et ses contrôles de séparation. Ne pas commencer
cette implémentation, le benchmark, les entraînements, SHAP, l'intégration web ou
le rapport final dans la présente phase.
