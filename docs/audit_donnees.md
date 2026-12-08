# Audit des données du benchmark supervisé

Phase A, commencée le 7 décembre 2026, vérifiée le 8 décembre 2026. Référence inspectée :
`4367b7346e265cc459e7231ddcb6dd24d22df5f9`, branche `main`, arbre propre avant
les ajouts. Le [protocole associé](protocole_conformite.md) propose le futur benchmark,
en attente de validation. Les mesures ci-dessous proviennent du **profilage uniquement**,
sur un échantillon proposé pour le développement ; le nouveau
test n'est pas généré et aucune performance de modèle n'a été mesurée en phase A.

## 1. Provenance et règles réellement implémentées

Le dataset est produit localement par
[`dealer_dataset`](../src/shoe/game.py) : aucune donnée de joueur, casino, Kaggle
ou Hugging Face n'est importée. Il faut distinguer trois éléments :

- **Code** : le fichier [LICENSE](../LICENSE) porte la licence MIT, copyright 2026
  Alessandro Daouk et Wassim Ghnaya, pour le logiciel et sa documentation associée.
- **Provenance des observations** : simulations locales du générateur du projet,
  sans dataset externe. Cette provenance ne détermine pas automatiquement leur licence.
- **Artefacts générés** : aucune mention spécifique trouvée dans les fichiers
  inspectés n'établit explicitement les conditions applicables aux observations,
  poids entraînés, tableaux de résultats et figures. La portée du fichier racine
  pour ces artefacts reste à clarifier avec les auteurs. **On ne leur attribue
  donc pas automatiquement MIT.** Aucune nouvelle licence n'est décidée en phase A.

La reproduction technique par les graines et le code est documentée ; elle ne
constitue pas une affirmation de droits de redistribution des artefacts. Les
conditions de réutilisation explicites restent une décision des auteurs. Les
bibliothèques utilisées conservent leurs licences respectives.

Un jeu contient quatre cartes de chaque valeur 1 à 9 et seize cartes de valeur
10 (10, valet, dame, roi confondus). L'as vaut 1 ou 11 selon la main. À chaque
observation :

1. Mélanger à nouveau les 52 cartes avec `numpy.random.default_rng(seed)` (PCG64).
2. Tirer `k` uniformément dans les entiers de 2 à 37 inclus ; les `k` premières
   cartes représentent un historique visible, sans simuler les mains antérieures.
3. Prendre la carte à l'indice `k` comme carte visible du croupier. Soustraire les
   cartes du préfixe jusqu'à `k` inclus du jeu initial pour obtenir les non-vues.
4. La carte suivante est cachée ; elle reste incluse dans les comptes non vus.
   Compléter la main du croupier sans remise jusqu'à un total d'au moins 17.
5. Stocker le total 17–21, ou 22 pour BUST. Les entrées ont été constituées **avant**
   la révélation de la carte cachée et les tirages du croupier.

Le croupier reste sur 17 souple (S17), sans vérification préalable du blackjack
(no peek). Le simulateur de jeu associé n'a ni double ni split ni prime au naturel,
et utilise des récompenses −1/0/+1 ; ces récompenses ne sont pas la cible supervisée.

**Différence avec une partie :** `Shoe` conserve un sabot entre les manches et le
rebâtit sous 20 cartes ; le dataset recommence à chaque ligne et choisit une
profondeur uniforme, qui ne suit pas la fréquentation des états d'un joueur.
`Shoe.draw` peut aussi ajouter un jeu si une manche épuise les cartes. Ce cas peut
sortir des domaines du dataset à un seul jeu. Le benchmark ne valide pas cette
situation, ni les sabots multijeux, ni d'autres règles. L'absence de variables
joueur est cohérente pour prédire la loi du croupier sachant les non-vues ; le
choix de la distribution des compositions reste une hypothèse de simulation.

## 2. Dictionnaire des données brutes

Les noms ci-dessous explicitent les colonnes d'une matrice NumPy ; le générateur
ne produit pas un DataFrame nommé. `X` est int64 de forme `(n,11)`, `y` int64 de
forme `(n,)`. Aucun identifiant de session n'est émis : chaque ligne est un
nouveau mélange, et son indice suffit pour la traçabilité de la partition.

| Colonne | Nom | Signification | Domaine | Rôle / traitement |
|---|---|---|---|---|
| X[:,0] | upcard | Carte visible du croupier | Entier 1–10 ; 1 = as | Entrée catégorielle ; indicatrices en logistique, catégorielle en boosting, moins 1 en NB |
| X[:,1] | unseen_1 | Nombre d'as non vus | Entier 0–4 | Entrée de composition |
| X[:,2] | unseen_2 | Nombre de 2 non vus | Entier 0–4 | Entrée de composition |
| X[:,3] | unseen_3 | Nombre de 3 non vus | Entier 0–4 | Entrée de composition |
| X[:,4] | unseen_4 | Nombre de 4 non vus | Entier 0–4 | Entrée de composition |
| X[:,5] | unseen_5 | Nombre de 5 non vus | Entier 0–4 | Entrée de composition |
| X[:,6] | unseen_6 | Nombre de 6 non vus | Entier 0–4 | Entrée de composition |
| X[:,7] | unseen_7 | Nombre de 7 non vus | Entier 0–4 | Entrée de composition |
| X[:,8] | unseen_8 | Nombre de 8 non vus | Entier 0–4 | Entrée de composition |
| X[:,9] | unseen_9 | Nombre de 9 non vus | Entier 0–4 | Entrée de composition |
| X[:,10] | unseen_10 | Nombre de cartes valant 10 non vues | Entier 0–16 | Entrée de composition |
| y | dealer_outcome | Résultat final simulé | 17,18,19,20,21,22 | Cible seule ; jamais une entrée |

Les six classes sont : **17**, **18**, **19**, **20**, **21** (total final égal à ce
nombre), et **22/BUST** (tout total final supérieur à 21). Les probabilités seront
toujours ordonnées ainsi. Ni le nombre de tirages ni la carte cachée ne sont fournis.

Contraintes conjointes : `N=sum(unseen_r)=51-k`, donc `14 ≤ N ≤ 49` ; le compte
de la carte visible ne peut dépasser son effectif initial moins un. La différence
`DECK-unseen` comprend la carte visible et les `k` cartes précédentes. Les effectifs
sont donc corrélés ; vérifier les seuls domaines colonne par colonne ne suffit pas.

## 3. Dictionnaire des variables transformées

Les fonctions inspectées sont dans [`src/shoe/models.py`](../src/shoe/models.py).

| Variable / bloc | Définition | Type / domaine | Usage |
|---|---|---|---|
| N | Somme des dix comptes | Entier 14–49 | Calcul intermédiaire, pas une information supplémentaire |
| p_r, r=1,…,10 | unseen_r / N, une variable pour chaque rang | float64, [0,1], somme = 1 | Logistique et boosting |
| fraction_remaining | N / 52 | float64, [14/52,49/52] | Logistique et boosting |
| composition | [1,p_1,…,p_10,N/52] | 12 float64 ; premier terme constant | Fonction déterministe existante |
| I_d, d=1,…,10 | 1 si upcard=d, sinon 0 | Indicateurs 0/1 | Calcul intermédiaire logistique |
| I_d × composition_j | 10 blocs de 12, ordre d puis j | 120 float64 | Entrée logistique ; un seul bloc actif par ligne |
| [upcard,p_1,…,p_10,N/52] | Concaténation | 12 float64 ; première colonne déclarée catégorielle | Entrée HistGradientBoosting |
| [upcard−1,unseen_1,…,unseen_10] | Décalage de la première colonne, copie des autres | 11 int64, première colonne 0–9 | Entrée prévue de CategoricalNB |
| bucket Hi-Lo | Discrétisation du compte vrai aux seuils −2, −0,5, 0,5, 2 | Entier 0–4 | Baseline historique Table et RL ; absent des quatre entrées du nouveau benchmark |

Les comptes bruts et les proportions accompagnées de N contiennent la même
information (comptes récupérables par `p_r × N`). Il s'agit d'une comparaison
de familles avec représentations adaptées, pas d'un changement d'information.
Les blocs d'interaction et la somme des proportions introduisent des redondances :
les coefficients logistiques ne devront pas être interprétés comme des effets
causaux indépendants. Aucun paramètre de normalisation n'est appris ici.

## 4. Profil quantitatif exécuté

**Source de toutes les statistiques des sections 4 et 5** :
`src.shoe.game.dealer_dataset`, commit de référence, graine **2026120701**,
**100 000 observations**. Les mesures sont conservées sous `data_audit.profile`
du [protocole JSON](../results/7_conformite_supervisee/protocole.json).
Les indices de plis utilisent en plus la graine **2026120703**.

Les archives ont été inspectées en priorité (§6) : aucune matrice brute X/y
historique adaptée n'a été trouvée dans le checkout inspecté. Cet échantillon
borné de 100 000 lignes avait déjà été profilé avant réception de la fin des
consignes, sans entraînement, modification du simulateur ou relance de campagne.
Il est plus grand qu'un petit échantillon exploratoire ; nous conservons ses
statistiques au lieu de générer encore des données. Son utilisation comme futur
jeu de développement est une proposition à valider, pas un entraînement effectué.

| Cible | Effectif | Proportion |
|---|---:|---:|
| 17 | 14 667 | 14,667 % |
| 18 | 13 739 | 13,739 % |
| 19 | 13 681 | 13,681 % |
| 20 | 17 375 | 17,375 % |
| 21 | 12 204 | 12,204 % |
| BUST (22) | 28 334 | 28,334 % |
| Total | 100 000 | 100 % |

Toutes les classes sont suffisamment représentées pour cinq plis stratifiés.
Le déséquilibre reflète la loi simulée : aucun sur-échantillonnage, sous-échantillonnage
ou poids de classes n'est prévu, afin de conserver les probabilités naturelles.

| Contrôle | Mesure |
|---|---:|
| Valeurs manquantes/non finies dans X et y | 0 / 0 |
| Lignes avec carte, compte ou cible hors domaine | 0 |
| Lignes avec nombre de non-vues hors 14–49 | 0 |
| Lignes incompatibles avec le retrait de la carte visible | 0 |
| Paires (X,y) distinctes | 96 830 |
| Doublons exacts (X,y), occurrences au-delà de la première | 3 170 |
| États X distincts | 92 724 |
| Répétitions de X, occurrences au-delà de la première | 7 276 |
| Groupes de X apparaissant plusieurs fois | 3 282 |
| Lignes appartenant à ces groupes, premières occurrences incluses | 10 558 |
| Multiplicité maximale d'un état X | 73 |
| États X associés à plusieurs cibles différentes | 2 760 |

Les dix valeurs de carte visible, les cinq valeurs 0–4 de chaque compte 1–9 et
les dix-sept valeurs 0–16 du compte 10 sont observées. Les 36 profondeurs admissibles
sont représentées ; leurs effectifs sont dans le JSON. Les transformations existantes
ont été calculées : dimensions `(100000,120)` pour la logistique et `(100000,12)`
pour le boosting, float64, aucune valeur non finie.

**Les 3 170 répétitions exactes ne sont pas des erreurs de copie détectées.** La
génération réinitialise un nouveau mélange par ligne dans un espace discret ; des
compositions identiques et même des couples (X,y) identiques sont attendus. Les
2 760 états associés à plusieurs cibles illustrent l'incertitude résiduelle du
croupier. On conserve toutes les lignes et leur multiplicité naturelle. Dédupliquer
biaiserait la distribution, notamment au profit des compositions rares.

Ces contrôles de domaines et de partition n'établissent pas l'indépendance par un
test statistique et ne constituent pas une preuve exhaustive de toutes les règles
du simulateur. L'absence de sabot/session partagé est établie par la lecture de
la boucle du générateur. L'identité de X n'est pas une fuite entre plis ; la
réutilisation d'une même ligne ou d'une trajectoire partagée en serait une.

## 5. Partition contrôlée et empreintes

Les cinq validations ont chacune 20 000 lignes ; les trains associés en ont 80 000.
Les indices train/validation sont disjoints, et chaque ligne apparaît exactement
une fois en validation. Au moins 2 440 observations de chaque classe sont présentes
dans chaque validation. Les effectifs complets par pli sont archivés.

- SHA256 de X puis y (int64 petit-boutiste, ordre C) :
  `f085e66b8fd2a623229ed0f2809e74e8b9f42f43eb2d6a5734e266d467c803f6`.
- SHA256 du numéro de pli par ligne (même format) :
  `7263a83cf87b3a5420776f7ff5ef53e088447ef0b9acc8e623917713b8eb73ae`.

Le JSON conserve les empreintes de `game.py`, de `models.py` et de `uv.lock`,
ainsi que les versions Python, NumPy et scikit-learn. Les empreintes de l'ancien
protocole et de l'ancien script de profilage sont des traces historiques du calcul
initial, pas des références au contenu courant. Le futur benchmark devra produire
un manifeste actualisé : une graine seule n'identifie pas un dataset après
modification du générateur. Aucune CV avec entraînement ou score n'a été réalisée ;
les indices seuls avaient été préparés avant réception du complément des consignes.

## 6. Sources historiques inspectées et réutilisation

| Source | Ce qui existe et reste conservé | Conséquence pour le nouveau benchmark |
|---|---|---|
| `src/supervised/data.py`, `model.py`, `train.py` | Paquet infini, une seule entrée carte visible ; logistique et table ; graines 42/43/123 | Ne pas mélanger ces lignes aux données du sabot fini |
| `models/supervised/metadata.json`, première campagne `modele1/` | Empreintes, tailles et scores historiques, modèle livré | Traçabilité et contexte ; pas un nouveau test vierge |
| `src/supervised/learning_curve.py` | Graines 10000+3i, 10001+3i, 10002+3i, i=0…4 | Courbes existantes conservées |
| `src/audit/core.py`, `campaign.py`, `variant.py` et plans/configs associés | Variantes à remise, graines de données 31000+10i (pilote), 41000+10i (principale), 71000+10i (uniforme), validations/tests décalés | Ne pas relancer ces campagnes pour la conformité supervisée |
| `src/shoe/campaign.py`, `results/5_sabot_fini/config.json`, `supervised.csv` | 9 groupes ; tailles 1000/5000/20000/100000 imbriquées ; 153 lignes de scores, dont 144 ajustements et 9 références exactes | Résultats existants contextuels ; sélection historique sur holdout, pas sur CV |
| `src/shoe/confirm.py`, `results/6_confirmation_sabot/plan.json`, `mesures/supervised.csv` | Confirmation sur 9 groupes, logistique et table ; 18 lignes de scores | Conserver la confirmation ; ses tests ont déjà été analysés |
| `src/shoe/extend.py`, `results/5_sabot_fini/prolongation/` | Prolongation RL reprenant les données du sabot fini | Aucun nouveau besoin d'entraînement RL |

En sabot fini, campagne 5 : développement `120000+10i`, validation `125000+10i`,
test `128000+10i`, RL `130000+10i+r`, `i=0…8`. Réglage distinct : graines de données
`140000+s` et validation `140000+s+1`, `s=100,101,102`. Ces graines de réglage se
recouvrent entre tâches adjacentes : elles ne seront **pas** reprises comme jeux
indépendants du benchmark. Le standardiseur RL utilise 150000.

Confirmation 6 : développement `220000+10i`, validation `225000+10i`, test
`228000+10i`, RL `230000+10i+r`. Les sabots d'évaluation utilisent les plages
[1000000,1300000), [2000000,2020000), [3000000,3300000) ; l'export web utilise
[5000000,5020000). Ces identifiants sont distincts des nouvelles graines > 2 milliards.
Les autres graines de diagnostic, de bootstrap, de tests et de démonstration
inspectées n'utilisent pas les quatre nouvelles valeurs.

Les observations brutes de ces campagnes ne sont pas livrées comme CSV/parquet
de X et y dans ce checkout : les CSV sont des résultats, et les NPZ des agents.
Les générateurs et configurations permettent de reconstruire les données.
`models/supervised/stand_values.npy` est une table de valeurs d'action, pas un
dataset d'entraînement. Le profil de cette phase porte donc sur l'échantillon
simulé décrit au §4, pas sur une fusion des CSV de scores.

Les comptes de lignes de résultats ci-dessus sont un inventaire de fichiers,
pas des tailles de datasets fusionnés. Campagne 5 : 9 groupes, train de
1000/5000/20000/100000 mains (préfixes d'un même jeu par groupe), validation
10 000, test 3 000, graines données dans les paragraphes précédents. Confirmation
6 : 9 groupes de 100 000 mains train, 10 000 validation, 3 000 test avec ses
propres graines. Ces tailles et graines sont aussi structurées dans
`data_audit.historical_sources` du JSON.

## 7. Décisions et limites

Pas de dataset externe ni d'enrichissement supplémentaire : la composition exacte
des non-vues enrichit déjà le modèle à seule carte visible et suffit à la question
retenue. La loi exacte `exact_dealer` reste une référence scientifique historique ;
elle ne fournit ni cibles molles ni variables d'entrée à ce benchmark, et aucun
calcul exhaustif de l'oracle n'est nécessaire pour cette phase.

Des données simulées supplémentaires peuvent réduire la variance d'estimation,
mais ne suppriment ni les erreurs de spécification, ni la différence avec les états
rencontrés en jeu, ni une fuite vers le test. Le futur diagnostic de surapprentissage
comparera pertes train/CV puis test final ; ces écarts ne peuvent pas encore être
annoncés pour les nouveaux modèles. Aucun gagnant n'est présumé à partir des
résultats historiques. L'interprétabilité devra aussi tenir compte des dépendances
entre comptes et des contraintes de faisabilité des états perturbés.

## 8. Reproduction du profil et état de livraison

Le calcul initial utilisait Python 3.12.7, NumPy 2.5.4 et scikit-learn 1.9.1.
La régénération du seul échantillon et de ses indices, réalisée le 8 décembre avant
réception de la fin des consignes, a reproduit les empreintes du 7 décembre. Aucun
modèle n'a été ajusté. Les contrôles techniques du profilage ne sont pas des
résultats du benchmark. Aucun nouveau calcul de partition, profilage ou métrique
n'a été lancé pour intégrer le complément.

Pour conserver exactement trois nouveaux fichiers, la mesure détaillée a été
regroupée dans `protocole.json`. Les fichiers auxiliaires de profilage et de tests
créés avant réception du complément sont retirés de la livraison ; aucune commande
vers un module désormais absent n'est requise. Les deux README ont été remis à
leur version historique. Les anciennes expériences, modèles, simulateurs et
fichiers de dépendances n'ont pas changé.

La méthode de reproduction du profil est documentée ci-dessous, sans exécuter ce
bloc lors de cette correction et sans créer de fichier Python supplémentaire.
Elle ne prépare pas de plis et ne lance aucun entraînement :

```python
import hashlib
import numpy as np
from src.shoe.game import DECK, dealer_dataset
from src.shoe.models import features, Boosting

# Source unique : générateur au commit 4367b7346e265cc459e7231ddcb6dd24d22df5f9.
n, seed = 100_000, 2026120701
X, y = dealer_dataset(n, seed)
print("source=src.shoe.game.dealer_dataset", "n=", n, "seed=", seed)
print("types", X.dtype, y.dtype)
print("classes", {int(k): (int((y == k).sum()), float((y == k).mean()))
                  for k in range(17, 23)})
print("missing/nonfinite", int((~np.isfinite(X)).sum()), int((~np.isfinite(y)).sum()))
up, u = X[:, 0], X[:, 1:]
N = u.sum(axis=1)
valid_up = (up >= 1) & (up <= 10)
indices = np.clip(up - 1, 0, 9)  # protection d'index, pas correction des données
valid = (valid_up & ((u >= 0) & (u <= DECK)).all(axis=1)
         & (N >= 14) & (N <= 49)
         & (u[np.arange(n), indices] <= DECK[indices] - 1)
         & np.isin(y, np.arange(17, 23)))
print("invalid rows", int((~valid).sum()))
states, multiplicities = np.unique(X, axis=0, return_counts=True)
pairs = np.unique(np.column_stack([X, y]), axis=0)
_, outcomes = np.unique(pairs[:, :-1], axis=0, return_counts=True)
print("unique X, exact pairs", len(states), len(pairs))
print("excess repeated X, exact duplicates", n-len(states), n-len(pairs))
print("repeated groups, rows in groups", int((multiplicities > 1).sum()),
      int(multiplicities[multiplicities > 1].sum()))
print("max multiplicity, states with multiple targets", int(multiplicities.max()),
      int((outcomes > 1).sum()))
print("column ranges", [(int(c.min()), int(c.max()), len(np.unique(c))) for c in X.T])
print("remaining counts", {k: int((N == k).sum()) for k in range(14, 50)})
for name, transformed in [("logistic", features(X)), ("boosting", Boosting._x(X))]:
    print(name, transformed.shape, transformed.dtype, int((~np.isfinite(transformed)).sum()))
print("sha256", hashlib.sha256(X.astype("<i8").tobytes(order="C")
                              + y.astype("<i8").tobytes(order="C")).hexdigest())
```

La taille du développement et du test, le choix CategoricalNB, la grille de
boosting, le budget de calcul et les conditions de réutilisation restent à valider
comme indiqué au §8 du protocole. **Le benchmark est documenté, non exécuté ;
la phase s'arrête ici avant toute implémentation ou campagne d'entraînement.**
