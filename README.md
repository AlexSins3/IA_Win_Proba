# 🥋 Kata Match Predictor

**Qui remportera le match ?** Déposez les vidéos de deux prestations de kata :
l'application les normalise, extrait les mouvements du corps image par image,
puis compare les deux séquences avec un réseau de neurones sur graphe (GNN)
entraîné sur des compétitions officielles (Series A et Premier League / K1).

En quelques minutes, vous obtenez :

- la **vidéo gagnante prédite** et l'**écart** entre les deux prestations ;
- le **score de drapeaux le plus probable** (3–2, 4–1 ou 5–0) ;
- les **probabilités de victoire** de chaque côté ;
- les deux vidéos avec le **squelette animé** du karatéka, téléchargeables ;
- des **indicateurs de qualité** de l'analyse et un export JSON complet.

> ⚠️ Il s'agit d'une aide expérimentale issue d'un modèle statistique. Elle ne
> remplace pas la décision des juges.

---

## Sommaire

1. [Lancer l'application](#1-lancer-lapplication)
2. [Parcours utilisateur, écran par écran](#2-parcours-utilisateur-écran-par-écran)
3. [Lire les résultats](#3-lire-les-résultats)
4. [Ce qui se passe sous le capot](#4-ce-qui-se-passe-sous-le-capot)
5. [Confidentialité des vidéos](#5-confidentialité-des-vidéos)
6. [Bonnes pratiques et limites](#6-bonnes-pratiques-et-limites)
7. [Script de la vidéo de démonstration](#7-script-de-la-vidéo-de-démonstration)
8. [Outil interne : validation des clips](#8-outil-interne--validation-des-clips)
9. [Le projet autour de la webapp](#9-le-projet-autour-de-la-webapp)

---

## 1. Lancer l'application

### En local

Prérequis : Python 3.11+ et **FFmpeg** (`ffmpeg` et `ffprobe` accessibles dans le `PATH`).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -e ".[ui,gnn]"
kata-pipeline predict-ui
```

L'application s'ouvre dans le navigateur (par défaut sur `http://localhost:8501`).
Équivalent sans la CLI : `streamlit run src/kata_pipeline/prediction/app.py`.

### Sur Streamlit Community Cloud

Le dépôt est prêt à être déployé tel quel :

| Fichier | Rôle |
| --- | --- |
| `requirements.txt` | installe le projet avec les extras `ui` et `gnn` |
| `packages.txt` | installe FFmpeg et les bibliothèques Linux (OpenGL/EGL) requises par OpenCV et MediaPipe |
| `.streamlit/config.toml` | thème clair, limite d'upload à **2 Go** par fichier, télémétrie désactivée |

Fichier principal à renseigner : `src/kata_pipeline/prediction/app.py`.

### Choisir le modèle

Par défaut l'app charge le checkpoint `models/outcome.pt` et la configuration
`runs/outcome_20260915_100930/config.yaml`. Pour tester un autre modèle :

| Variable d'environnement | Valeur |
| --- | --- |
| `KATA_PREDICTION_MODEL` | chemin vers un checkpoint `.pt` |
| `KATA_PREDICTION_CONFIG` | chemin vers le `config.yaml` du run correspondant |

Le checkpoint et sa configuration doivent provenir du même entraînement
(même squelette, mêmes features).

---

## 2. Parcours utilisateur, écran par écran

L'application tient sur une seule page qui passe par trois états :
**dépôt → analyse → résultats**.

### Écran 1 — Accueil et dépôt des vidéos

![Écran d'accueil](docs/screenshots/01_accueil.png)

En haut de page :

- le bandeau **KATA · MOTION INTELLIGENCE** ;
- le titre **« Qui remportera le match ? »** ;
- une phrase d'explication : *« Déposez deux prestations. Le moteur normalise les
  vidéos, extrait les mouvements et compare les séquences avec le modèle GNN. »*

En dessous, deux zones de dépôt face à face, séparées par un badge **VS** :

| À gauche | Au centre | À droite |
| --- | --- | --- |
| **VIDÉO 1** (libellé rouge, côté *Aka*) | badge **VS** | **VIDÉO 2** (libellé bleu, côté *Ao*) |

**Actions de l'utilisateur :**

1. Glisser-déposer (ou **Browse files**) la première prestation dans **VIDÉO 1**.
   Une confirmation verte s'affiche : `✓ nom_du_fichier.mp4 · 48.3 Mo`.
2. Faire de même pour **VIDÉO 2**.
3. Le bouton **Prédire le gagnant** s'active. Tant qu'il manque une vidéo, il reste
   grisé avec le message *« Ajoutez les deux vidéos pour activer la prédiction. »*
4. Cliquer sur **Prédire le gagnant**.

Formats acceptés : tout ce que FFmpeg sait décoder (MP4, MOV, MKV, AVI, WebM,
vidéos de smartphone…), jusqu'à 2 Go par fichier. L'extension n'est pas prise
en compte : c'est le contenu réel du fichier qui est vérifié.

Sous le bouton, une note rappelle : *« 🔒 Les fichiers sources sont traités dans
un dossier temporaire et supprimés dès la fin de l'analyse. »*

### Écran 2 — Analyse en direct

![Analyse en cours](docs/screenshots/02_analyse.png)

La section **Analyse en cours** affiche une barre de progression et une liste
d'étapes qui passent de ⏳ à ✅ au fur et à mesure :

| Étape affichée | Progression |
| --- | --- |
| Deux fichiers reçus | 8 % |
| Vidéos normalisées en MP4/H.264 | 20 → 32 % |
| Poses extraites — vidéo 1 | 45 % |
| Squelette prêt — vidéo 1 | 57 % |
| Poses extraites — vidéo 2 | 70 % |
| Squelette prêt — vidéo 2 | 82 % |
| Prédiction du modèle terminée | 96 % |
| Vidéos sources et intermédiaires supprimées | 100 % |

**Moment clé pour la démo :** dès que le squelette de la vidéo 1 est prêt, il
apparaît en lecture automatique sous le titre *« Squelettes disponibles pendant
l'analyse »*, pendant que la vidéo 2 est encore traitée. Le squelette de la
vidéo 2 le rejoint ensuite à droite.

À la fin, le bloc d'étapes se replie sur **Analyse terminée** et la page bascule
automatiquement sur les résultats. En cas de problème (fichier sans piste vidéo,
FFmpeg absent…), le bloc passe en rouge **La prédiction a échoué** avec un
message explicite.

Durée indicative : de quelques dizaines de secondes à quelques minutes selon la
longueur des vidéos et la machine (CPU ou GPU).

### Écran 3 — Résultats

![Résultats](docs/screenshots/03_resultats.png)

Les résultats se lisent de haut en bas :

1. **Carte de verdict** (fond sombre) :
   - `PRÉDICTION FINALE`
   - **Vidéo 1 gagnante** ou **Vidéo 2 gagnante**
   - *Écart entre les prestations : 34.2 %* (en rouge si la vidéo 1 gagne, en bleu sinon)
   - *Score le plus probable : **5–0** pour la vidéo 1*
2. **Probabilités de victoire** : une barre par vidéo (rouge pour la 1, bleue
   pour la 2) avec le pourcentage, et en dessous le **score technique latent**
   de chaque prestation.
3. **Vidéos avec squelette motion** : les deux vidéos annotées côte à côte,
   chacune avec son bouton **Télécharger le squelette 1 / 2** (fichier MP4).
4. **Qualité de l'analyse** : pour chaque vidéo, le nom du fichier d'origine,
   la **durée analysée**, le nombre de **frames de pose**, le **taux de
   détection du corps** (avec barre) et les caractéristiques techniques
   (résolution · fps · taille).
5. **Résultats techniques et traçabilité** (section repliable) : nombre de
   fenêtres analysées par vidéo, device utilisé (CPU/CUDA), accuracy et ROC AUC
   de validation du checkpoint, JSON complet et bouton **Télécharger les
   résultats JSON**.
6. **Avertissement** rappelant le caractère expérimental de la prédiction.
7. Bouton **↻ Prédire un autre match** : efface les résultats et les vidéos
   en mémoire et ramène à l'écran 1 avec des zones de dépôt vides.

---

## 3. Lire les résultats

### Probabilités et écart

Le modèle calcule la probabilité que chaque prestation l'emporte. Les deux
probabilités somment toujours à 100 %. L'**écart entre les prestations** est
simplement leur différence : 62 % contre 38 % donne un écart de 24 %.

Pour éviter tout biais lié à l'ordre de dépôt, le modèle évalue le match dans
les deux sens (1 contre 2, puis 2 contre 1) et fait la moyenne. Inverser les
deux vidéos donne donc le même résultat, en miroir.

### Score le plus probable

En kata, cinq juges lèvent un drapeau. L'écart est converti en score de drapeaux :

| Écart entre les prestations | Score affiché | Lecture |
| --- | --- | --- |
| moins de 10 % | **3–2** | match très serré |
| de 10 % à 30 % inclus | **4–1** | avantage net |
| plus de 30 % | **5–0** | domination |

### Score technique latent

C'est la valeur interne que le modèle attribue à chaque prestation pour les
comparer : plus elle est élevée, plus la prestation est favorisée. **Ce n'est ni
une note sur 10 ou sur 100, ni un score officiel des juges** ; seule la
comparaison entre les deux valeurs d'un même match a du sens.

### Vidéo squelette

Sur chaque vidéo annotée :

- le squelette relie **15 articulations** (tête, épaules, coudes, poignets,
  hanches, genoux, chevilles, pieds) ;
- la **couleur de chaque articulation indique sa vitesse** : bleu = lent,
  rouge = rapide ;
- des **traînées** suivent les poignets et les chevilles pour visualiser la
  trajectoire des techniques.

La vidéo annotée est rendue à la cadence de l'analyse (10 images/seconde) : elle
paraît donc moins fluide que l'original, c'est normal.

### Qualité de l'analyse

Le **taux de détection du corps** est la part des images où un karatéka a été
détecté avec une confiance suffisante. Au-dessus de ~90 %, l'analyse est
fiable ; en dessous de ~70 %, la prédiction doit être prise avec prudence
(athlète masqué, trop petit, sortant du cadre…).

---

## 4. Ce qui se passe sous le capot

```
 Vidéo 1 ─┐                                              ┌─> Squelette animé 1
          ├─> FFmpeg ─> MediaPipe Pose ─> Features ─> GNN ├─> Probabilités, écart, score
 Vidéo 2 ─┘   (MP4)     (15 articulations)  (fenêtres)     └─> Squelette animé 2
```

1. **Normalisation (FFmpeg)** — chaque fichier est vérifié par `ffprobe`
   (présence d'une piste vidéo, dimensions valides), puis converti en MP4/H.264,
   30 images/s constantes, largeur max 1280 px, sans audio ni métadonnées.
2. **Extraction des poses (MediaPipe)** — 10 images par seconde sont analysées ;
   chaque image produit 15 articulations en 3D avec un score de confiance.
3. **Squelette animé** — les poses sont redessinées sur la vidéo (couleur =
   vitesse, traînées sur poignets et chevilles) puis ré-encodées en H.264 pour
   être lisibles dans tous les navigateurs.
4. **Préparation des features** — interpolation des trous courts (≤ 0,5 s),
   normalisation par rapport au torse, calcul des positions, des mouvements
   (différences entre images) et des angles articulaires, puis découpage en
   fenêtres de 12 s avec un pas de 6 s (16 fenêtres max).
5. **Inférence (ST-GCN)** — chaque fenêtre est encodée par un réseau
   spatio-temporel sur le graphe du squelette ; les fenêtres sont agrégées en
   une représentation de la prestation, puis un comparateur produit la
   probabilité de victoire et le score technique latent de chaque côté.

Code correspondant :

| Fichier | Contenu |
| --- | --- |
| [src/kata_pipeline/prediction/app.py](src/kata_pipeline/prediction/app.py) | interface Streamlit (écrans, styles, session) |
| [src/kata_pipeline/prediction/pipeline.py](src/kata_pipeline/prediction/pipeline.py) | normalisation FFmpeg, extraction de poses, indicateurs de qualité, score probable, rendu web du squelette |
| [src/kata_pipeline/gnn/predict.py](src/kata_pipeline/gnn/predict.py) | chargement du checkpoint et inférence symétrique |
| [src/kata_pipeline/gnn/viz/overlay.py](src/kata_pipeline/gnn/viz/overlay.py) | dessin du squelette, couleurs de vitesse et traînées |

---

## 5. Confidentialité des vidéos

- Les vidéos déposées sont écrites dans un **dossier temporaire unique** par
  prédiction, supprimé automatiquement à la fin de l'analyse, **même en cas
  d'erreur**.
- La conversion retire la **piste audio** et toutes les **métadonnées**
  (appareil, date, géolocalisation…).
- Après l'analyse, la page se recharge pour libérer les vidéos sources gardées
  par les zones de dépôt. Seules les deux vidéos squelette restent en mémoire
  pour l'affichage et le téléchargement.
- **Prédire un autre match** efface aussi ces vidéos squelette de la session.
- Rien n'est conservé sur disque ni envoyé à un service tiers ; le JSON exporté
  ne contient que les noms de fichiers d'origine et des indicateurs techniques.

---

## 6. Bonnes pratiques et limites

**Pour une prédiction fiable :**

- un seul karatéka bien visible, **en entier** dans le cadre (pieds compris) ;
- une vidéo par prestation, idéalement coupée du salut d'entrée au salut de fin ;
- un plan fixe, pris de face ou de trois-quarts, comme en compétition ;
- deux vidéos filmées dans des conditions comparables.

**Limites connues :**

- le modèle a été entraîné sur des vidéos de compétitions officielles de kata
  **féminin** (SA et K1) : il est moins fiable sur du kata masculin, des vidéos
  d'entraînement, amateurs ou très différentes ;
- il juge le **mouvement du corps** uniquement : pas le kiai, pas le regard,
  pas la tenue ;
- plusieurs personnes dans le champ (juges, arbitre, public) peuvent perturber
  la détection ;
- la précision du modèle mesurée en validation est indiquée dans la section
  *Résultats techniques et traçabilité* ; elle reste celle d'un prototype.

**Messages d'erreur fréquents :**

| Message | Cause probable |
| --- | --- |
| *ffmpeg est requis pour lire et convertir les vidéos…* | FFmpeg non installé ou absent du `PATH` |
| *Le fichier ne contient aucune piste vidéo exploitable.* | fichier audio, image, ou vidéo corrompue |
| *Le fichier vidéo est vide ou introuvable.* | upload interrompu |
| *Checkpoint du modèle introuvable* | `models/outcome.pt` absent ou `KATA_PREDICTION_MODEL` erroné |

---

## 7. Script de la vidéo de démonstration

Proposition de parcours pour une vidéo de présentation d'environ **2 min 30**,
alternant captures d'écran de l'application et voix off.

### Préparation

- Choisir deux vidéos courtes (30 à 90 s) d'un **vrai match** dont le résultat
  est connu, pour pouvoir le comparer à la prédiction à la fin.
- Lancer l'app en local (`kata-pipeline predict-ui`), navigateur en plein écran,
  zoom à 100 %, fenêtre en 1920×1080.
- Faire un premier passage « à blanc » pour que MediaPipe et le modèle soient
  déjà chargés : l'analyse filmée sera plus rapide.
- Prévoir de couper ou accélérer (×4) le montage pendant l'analyse.

### Storyboard

| # | Durée | À l'écran | Action | Voix off (suggestion) |
| --- | --- | --- | --- | --- |
| 1 | 0:00–0:10 | Extraits des deux katas en plein écran | — | « Deux karatékas, un même tapis, cinq juges. Et si une IA pouvait anticiper leur décision ? » |
| 2 | 0:10–0:25 | Page d'accueil : titre, sous-titre, zones VIDÉO 1 / VS / VIDÉO 2 | Survol lent de la page | « Voici Kata Match Predictor. Le principe est simple : on dépose deux prestations, l'application désigne la plus convaincante. » |
| 3 | 0:25–0:40 | Zone VIDÉO 1 puis VIDÉO 2 | Glisser-déposer des deux fichiers ; confirmations vertes ; le bouton s'active | « Tout format vidéo est accepté. Dès que les deux fichiers sont chargés, le bouton de prédiction s'active. » |
| 4 | 0:40–0:45 | Note 🔒 sous le bouton | Zoom sur la note, puis clic sur **Prédire le gagnant** | « Les vidéos sont traitées localement et supprimées dès la fin de l'analyse. » |
| 5 | 0:45–1:05 | Barre de progression et étapes ⏳ → ✅ (accéléré) | — | « L'application convertit les vidéos, puis détecte quinze articulations du corps, dix fois par seconde. » |
| 6 | 1:05–1:20 | Apparition du premier squelette animé pendant l'analyse | Zoom sur la vidéo squelette | « Le squelette apparaît déjà : chaque articulation passe du bleu au rouge selon sa vitesse, et les traînées suivent mains et pieds. » |
| 7 | 1:20–1:30 | Fin de l'analyse, bascule sur la carte de verdict | — | « Un réseau de neurones sur graphe, entraîné sur des compétitions internationales, compare alors les deux prestations. » |
| 8 | 1:30–1:50 | Carte de verdict : gagnant, écart, score probable | Zoom sur le score 3–2 / 4–1 / 5–0 | « Verdict : vidéo 1 gagnante, avec un score probable de 4 drapeaux à 1. L'écart traduit la netteté de la victoire. » |
| 9 | 1:50–2:05 | Probabilités et scores techniques latents | Survol des deux barres | « On voit la probabilité de victoire de chaque côté, et le score technique interne qui a servi à la comparaison. » |
| 10 | 2:05–2:15 | Vidéos squelette côte à côte | Lecture simultanée, clic sur **Télécharger le squelette 1** | « Les deux vidéos annotées peuvent être revues et téléchargées, pour l'athlète comme pour l'entraîneur. » |
| 11 | 2:15–2:22 | Qualité de l'analyse, puis section technique dépliée | Dépliage de *Résultats techniques et traçabilité* | « La qualité de détection est affichée pour chaque vidéo, et tout le détail est exportable en JSON. » |
| 12 | 2:22–2:30 | Avertissement puis clic sur **↻ Prédire un autre match** ; retour à l'accueil | — | « Un outil d'aide, pas un juge. Un clic, et l'on analyse le match suivant. » (+ comparaison avec le résultat réel du match) |

### Plans complémentaires utiles

- Un plan de coupe sur la vidéo squelette en plein écran (très visuel pour
  l'ouverture ou la fin).
- Une incrustation du tableau des scores (section 3) pendant la séquence 8.
- Un schéma simple *Vidéo → Squelette → Graphe → Verdict* pour la séquence 7.

Les captures d'écran référencées plus haut sont à placer dans
`docs/screenshots/` (`01_accueil.png`, `02_analyse.png`, `03_resultats.png`).

---

## 8. Outil interne : validation des clips

Une seconde interface Streamlit, réservée à la constitution du jeu de données,
permet de revoir les clips découpés automatiquement depuis les lives :

```bash
kata-pipeline validate
```

- **Barre latérale** : charge le dataset de clips le plus récent
  (`data/output/*_clips.csv`) ou un CSV déposé ; affiche le total de clips, les
  auto-validés et ceux à revoir ; filtres par **statut** et par **circuit** (SA/K1).
- **Navigation** : boutons **< Précédent** / **Suivant >** et compteur
  « Clip n / N ».
- **Clip courant** : lecture vidéo à gauche, métadonnées à droite (athlète,
  couleur, kata, compétition, tour, match, adversaire, score, issue, confiance,
  durée).
- **Validation** : **Valider**, **Rejeter**, **À corriger**, **Auto-valider**.
- **Correction des timestamps** : début/fin en secondes, puis **Sauvegarder les
  timestamps**.

Chaque modification crée d'abord une sauvegarde horodatée dans `data/backups/`.

---

## 9. Le projet autour de la webapp

La webapp est la vitrine d'une chaîne complète :

1. **Collecte** — les lives YouTube de compétitions sont téléchargés et
   alignés avec les résultats officiels (`scripts/build_pool_dataset.py`).
2. **Découpage** — détection automatique des katas dans les lives (score de
   mouvement, segments, appariement rouge/bleu) et génération d'un clip par
   prestation (`kata-pipeline run-pipeline`).
3. **Validation** — revue humaine des clips (section 8).
4. **Poses** — extraction des squelettes MediaPipe (`kata-pipeline gnn extract-poses`).
5. **Entraînement** — modèle « qui gagne » ST-GCN (`kata-pipeline gnn train-outcome`),
   dont le checkpoint `models/outcome.pt` est utilisé par la webapp.

Toutes les commandes, formats de fichiers et options sont détaillés dans
[GUIDE.md](GUIDE.md). Configuration de la détection : `config/default.yaml` ;
configuration du GNN : `config/gnn.yaml` et `config/outcome_stgcn_15j.yaml`.

### Architecture

```
src/kata_pipeline/
├── prediction/     # Webapp de prédiction (Streamlit) et ses services
├── validation/     # Interface de validation des clips (Streamlit)
├── gnn/            # Poses, features, modèles ST-GCN, entraînement, inférence, visualisation
├── detection/      # Détection des katas dans les lives
├── alignment/      # Alignement vidéo ↔ résultats officiels
├── video/          # Téléchargement et découpage vidéo
├── loaders/        # Lecture des datasets de compétitions et de lives
├── schemas/        # Modèles de données (Pydantic)
├── storage/        # Restauration des clips archivés sur Google Drive
├── utils/          # Timecodes, noms de fichiers, logs
└── cli.py          # Commande `kata-pipeline`
```

### Tests

```bash
pytest
pytest --cov=kata_pipeline
```
