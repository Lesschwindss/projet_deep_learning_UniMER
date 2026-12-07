# Projet d'introduction à la recherche sur l'archiecture UniMER (analyse des émotions puis de sentiments)

**Auteur :** \
Lucas SCHWINDENHAMMER (contact: lucas.schwindenhammer@gmail.com) \
Arthur BROUCHON

Ce dépôt présente une démarche d'initiation à la recherche autour de l'architecture **UniMER** (*Unified Multilingual Emotion Recognition with Prototype-Guided Attention Pooling*, Qin & Anastasiu, EMNLP 2026), avec une extension vers l'analyse de sentiments sur **CMU-MOSI** issue de l'article **DEVA** (*Enriching Multimodal Sentiment Analysis through Textual Emotional Descriptions of Visual-Audio Content*, Wu et al., AAAI 2025).

L'ensemble des expériences est mené en **modalité textuelle uniquement** (sans extraction ni traduction vidéo/audio en texte) dû à des contrantes matérielles via quantification **QLoRA 4 bits**.

---

## Structure du dépôt

```text
.
├── notebooks/               # Notebooks d'entraînement et d'évaluation (V1 à V5 + MOSI)
├── chargement_et_eval/      # Notebooks de chargement des modèles entrainées depuis Hugging Face et d'évaluation de leurs performances (voir la fin du readme afin de connaitre la marche à suivre pour les faire fonctionner)
├── requirements.txt         # Dépendances Python de l'environnement
└── README.md                # Présentation de la démarche, protocoles et résultats
```

---

## Matériel et Environnement d'Exécution

Toutes nos expériences ont été exécutées avec la configuration suivante :

* **GPU** : NVIDIA GeForce RTX 5070 Ti (16 Go VRAM)
* **Framework** : Python 3.12, PyTorch 2.14.1 (CUDA 13.4)
* **Optimisation mémoire** : Quantification 4 bits NF4 (`bitsandbytes`) avec calcul en `bfloat16`, *Gradient Checkpointing* et adaptateurs **LoRA** ($r = 64, \alpha = 128$, dropout $0.05$) appliqués aux projections d'attention (`q_proj`, `k_proj`, `v_proj`, `o_proj`) et FFN (`gate_proj`, `up_proj`, `down_proj`).

---

## Méthodologie et Progression Expérimentale

### Vue d'ensemble des versions

| Modèle | Dataset (Langue) | Backbone LLM | Pooling | Contexte ($k$) | Objectif scientifique |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **V1 (Simplifié)** | MELD (EN) | `google/gemma-3-12b-it` | Mean Pooling | 3 | Validation du pipeline simplifié en texte seul |
| **V2 (Prototypes)** | MELD (EN) | `google/gemma-3-12b-it` | Class-Prototype Attention | 20 | Implémentation du pooling par prototypes du papier |
| **V3 (Compact)** | MELD (EN) | `google/gemma-3-4b-it` | Class-Prototype Attention | 20 | Impact de la réduction de taille du LLM |
| **V4 (MELD)** | MELD (EN) | `meta-llama/Llama-3.1-8B-Instruct` | Class-Prototype Attention | 20 | Généralisation à une autre famille de LLM |
| **V4 (M3ED)** | M3ED (ZH) | `meta-llama/Llama-3.1-8B-Instruct` | Class-Prototype Attention | 20 | Évaluation cross-lingue sur le chinois |
| **V5 (Qwen)** | M3ED (ZH) | `Qwen/Qwen3-8B` | Class-Prototype Attention | 20 | Apport d'un LLM spécialisé sur le chinois |
| **V4 (MOSI)** | CMU-MOSI (EN) | `meta-llama/Llama-3.1-8B-Instruct` | Class-Prototype Attention | 8 | Transfert vers l'analyse de sentiments (papier DEVA) |

---

### Étape 1 — Dataset MELD :

#### Modèle V1 : Archiecture simplifiée (Mean Pooling sur MELD)

* **But de la démarche** : Établir un point de référence en modalité texte seul à partir du code simplifié, sans *Class-Prototype Attention Pooling*. Les représentations cachées du LLM sont agrégées par une simple moyenne (*Mean Pooling* masqué sur le padding) suivie d'une couche linéaire de classification vers les 7 émotions d'Ekman (`neutral`, `joy`, `surprise`, `anger`, `sadness`, `disgust`, `fear`).
* **Mise en place et paramètres** :
  * **Échantillon** : 800 énoncés d'entraînement (8,0 % du train complet) et 200 énoncés de test (7,7 % du test complet), conservant le déséquilibre naturel (ratio ~18:1).
  * **Entraînement** : Contexte $k = 3$, longueur max $512$ tokens, 4 époques, batch effectif 48 (`batch_size = 4`, `grad_accum = 12`), optimiseur `AdamW8bit` avec taux d'apprentissage fixe `5e-5` (sans scheduler ni jeu de validation).
  * **Fonction de perte** : Entropie croisée pondérée par le nombre effectif d'échantillons ($\beta = 0.9999$) et *label smoothing* ($\epsilon = 0.15$).
  * **Paramètres entraînables** : 261,88 M (2,10 % des 12,45 Md de paramètres).

#### Modèle V2 : Implémentation du Class-Prototype Attention Pooling

* **But de la démarche** : Résoudre l'effondrement des classes minoritaires et se rapprocher de l'architecture complète d'UniMER en remplaçant le *Mean Pooling* par le mécanisme de **Class-Prototype Attention Pooling** : chaque émotion $k \in \{1,\dots,7\}$ dispose d'un vecteur prototype apprenable $p_k$ qui calcule une attention dédiée sur les tokens avant concaténation et projection via un MLP (`7 × 3840 -> 512 -> 3840`, activation GELU, dropout $0.2$).
* **Mise en place et paramètres** :
  * **Échantillon** : 1 200 énoncés d'entraînement (12,0 %), 400 de validation (`dev`) et **2 610 énoncés de test (100 % du jeu de test officiel MELD)**.
  * **Entraînement** : Contexte étendu à $k = 20$, longueur max $1024$ tokens (troncature à gauche), 4 époques, batch effectif 16 (`batch_size = 4`, `grad_accum = 4`), taux d'apprentissage différenciés (`1e-4` pour LoRA, `2e-4` pour la tête de classification) avec *cosine scheduler* (warmup 6 %) et sauvegarde du meilleur modèle selon le `dev macro F1`.
  * **Fonction de perte** : Pondération adoucie ($\beta = 0.9985$) combinée à une régularisation KL ($\lambda = 0.02$).

#### Modèle V3 : Réduction de la taille du modèle

* **But de la démarche** : Évaluer le compromis coût/performance en remplaçant Gemma-3-12B par un backbone trois fois plus léger afin de vérifier si le *Class-Prototype Attention Pooling* suffit à préserver les performances sur les émotions rares.
* **Mise en place et paramètres** :
  * **Modèle** : `google/gemma-3-4b-it` (119,2 M de paramètres entraînables, soit 2,70 % du modèle).
  * **Échantillon & Hyperparamètres** : 1 200 énoncés d'entraînement, 400 de validation (`dev`) et 2 610 de test ; contexte $k = 20$, longueur max $1024$ tokens, 4 époques, batch effectif 16 (`batch_size = 4`, `grad_accum = 4`), `lr = 1e-4` (LoRA) / `2e-4` (tête), *cosine scheduler* (warmup 6 %), pondération $\beta = 0.9985$ et régularisation KL ($\lambda = 0.02$, sans *label smoothing*).

#### Modèle V4 : Généralisation à une autre architecture LLM (MELD)

* **But de la démarche** : Tester la portabilité de l'architecture UniMER (QLoRA + prototypes par classe) sur une famille de LLM différente de Gemma-3.
* **Mise en place et paramètres** :
  * **Modèle** : `meta-llama/Llama-3.1-8B-Instruct` (167,8 M de paramètres entraînables, soit 2,19 % des 7,67 Md de paramètres).
  * **Échantillon & Hyperparamètres** : 1 200 énoncés d'entraînement, 400 de validation (`dev`) et 2 610 de test ; contexte $k = 20$, longueur max $1024$ tokens, 4 époques, batch effectif 16 (`batch_size = 4`, `grad_accum = 4`), `lr = 5e-5` (LoRA) / `2e-4` (tête), *cosine scheduler* (warmup 6 %), pondération $\beta = 0.9985$, *label smoothing* ($\epsilon = 0.15$) et régularisation KL ($\lambda = 0.02$).

#### Les résultats sur MELD

| Modèle / Référence | Modalités | Train / Test | Accuracy | Weighted F1 (wF1) | Macro F1 (mF1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Papier UniMER (Best seed)** | Texte + Vidéo/Audio | 9 989 / 2 610 | **71,1 %** | **70,7 %** | **58,7 %** |
| **Papier UniMER (Ablation texte seul)** | Texte seul | 9 989 / 2 610 | 69,9 % | 69,3 % | 54,6 % |
| **Modèle V1 (Mean Pooling)** | Texte seul | 800 / 200 | 28,0 % | 34,1 % | 21,7 % |
| **Modèle V2 (Gemma-3-12B)** | Texte seul | 1 200 / 2 610 | 62,8 % | 62,5 % | 44,6 % |
| **Modèle V3 (Gemma-3-4B)** | Texte seul | 1 200 / 2 610 | 63,5 % | 61,2 % | 43,1 % |
| **Modèle V4 (Llama-3.1-8B)** | Texte seul | 1 200 / 2 610 | **67,2 %** | **66,8 %** | **51,9 %** |

**Détail F1 par classe sur MELD (Test complet — 2 610 énoncés) :**
* **Modèle V2** : `neutral` : 0,77 | `joy` : 0,58 | `surprise` : 0,57 | `anger` : 0,51 | `sadness` : 0,36 | `disgust` : 0,28 | `fear` : 0,04.
* **Modèle V3** : `neutral` : 0,78 | `joy` : 0,51 | `surprise` : 0,56 | `anger` : 0,51 | `sadness` : 0,31 | `disgust` : 0,24 | `fear` : 0,12.
* **Modèle V4** : `neutral` : 0,79 | `joy` : 0,63 | `surprise` : 0,59 | `anger` : 0,58 | `sadness` : 0,48 | `disgust` : 0,35 | `fear` : 0,22.

#### Explications des différences des résultats

* **Rupture entre V1 et V2 (+34,8 pts d'Accuracy, +22,9 pts de mF1)** : En V1, le *Mean Pooling* dilue le signal émotionnel de l'énoncé cible dans l'ensemble de la séquence. L'introduction des **7 prototypes d'attention** en V2 permet à chaque classe d'extraire spécifiquement les tokens pertinents dans un historique conversationnel élargi ($k = 20$).
* **Robustesse à la compression du modèle (V2 12B vs V3 4B)** : Diviser par trois la taille du modèle (`gemma-3-4b-it`) ne réduit le Macro F1 que de 1,5 point (44,6 % contre 43,1 %) et maintient l'Accuracy globale (~63 %). Le modèle 12B conserve une meilleure finesse sémantique sur `joy` (0,58 vs 0,51) et `sadness` (0,36 vs 0,31).
* **Supériorité de Llama-3.1-8B sur Gemma-3-12B (V4 vs V2 : +4,4 pts Acc, +7,3 pts mF1)** : Malgré un nombre de paramètres inférieur à Gemma-3-12B, `Llama-3.1-8B-Instruct` surpasse nettement Gemma sur l'ensemble des 7 émotions, avec un bond marqué sur les classes minoritaires (`sadness` : 0,48 vs 0,36 ; `disgust` : 0,35 vs 0,28 ; `fear` : 0,22 vs 0,04). Cette différence s'explique par la qualité des représentations conversationnelles en anglais de Llama-3.1, combinée au retour du *label smoothing* ($\epsilon = 0.15$) et à un taux d'apprentissage LoRA plus modéré (`5e-5` contre `1e-4`) qui limite le surapprentissage sur un échantillon restreint.
* **Écart résiduel avec le papier UniMER** : Avec seulement **12 % des données d'entraînement** (1 200 contre 9 989 énoncés), une fenêtre de contexte réduite de moitié ($k = 20$ contre $40$) et une quantification QLoRA 4 bits, V4 approche à **2,7 points** le score texte seul des auteurs (67,2 % contre 69,9 % d'Accuracy). L'écart restant avec la version multimodale complète (71,1 % Acc / 58,7 % mF1) illustre la limite du texte seul sur MELD : l'ironie, le sarcasme ou la peur sur des répliques courtes dépendent fortement de l'intonation vocale et des expressions faciales.

#### Conclusion des résultats sur MELD

* **Validation de l'architecture** : Le *Class-Prototype Attention Pooling* est le composant déterminant d'UniMER.
* **Importance du choix du backbone** : À budget mémoire contraint, l'adéquation du pré-entraînement conversationnel du LLM (`Llama-3.1-8B`) a plus d'impact sur la généralisation que le simple volume brut de paramètres (`Gemma-3-12B`).

---

### Étape 2 — Dataset ME3D :

* **But de la démarche** : Reproduire le protocole multilingue d'UniMER sur le dataset conversationnel chinois **M3ED** (24 449 énoncés, 7 classes Ekman, ratio de déséquilibre 11:1, évalué en texte seul dans l'article en raison des restrictions de droits sur les vidéos). Comparer notre meilleur modèle sur MELD (**V4 - llama-3.1**) à un modèle spécialisé sur la langue chinoise (**V5 — Qwen**).
* **Mise en place et paramètres** :
  * **Modèle V4 (M3ED)** : Modèle `meta-llama/Llama-3.1-8B-Instruct` (167,8 M paramètres entraînables, 2,19 %) ; découpage chronologique 70 % / 15 % / 15 % par dialogue (17 365 train, 3 558 dev, 3 526 test complets) sous-échantillonné à **1 200 train (6,9 %) / 400 dev (11,2 %) / 2 610 test (74,0 %)** ; contexte $k = 20$, longueur max $1024$ tokens, 4 époques, batch effectif 16 (`batch_size = 4`, `grad_accum = 4`), `lr = 5e-5` (LoRA) / `2e-4` (tête), *cosine scheduler* (warmup 6 %), $\beta = 0.9985$, *label smoothing* ($\epsilon = 0.15$) et régularisation KL ($\lambda = 0.02$).
  * **Modèle V5 (Qwen)** : Modèle `Qwen/Qwen3-8B` (174,6 M paramètres entraînables, soit 2,25 % des 7,74 Md de paramètres) ; mêmes splits, sous-échantillons (**1 200 / 400 / 2 610**) et hyperparamètres que V4 (M3ED).
* **Résultats et comparaison avec UniMER (M3ED — Texte seul)** :

| Modèle / Référence | Modèle | Train / Test | Accuracy | Weighted F1 (wF1) | Macro F1 (mF1) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Papier UniMER (5-seed mean)** | Gemma-3-12B | 17 114 / 3 667 | 56,3 ± 0,7 % | 55,5 ± 0,4 % | 45,9 ± 0,3 % |
| **Papier UniMER (Best seed)** | Gemma-3-12B | 17 114 / 3 667 | **56,9 %** | **56,1 %** | **46,2 %** |
| **Modèle V4 (M3ED)** | `Llama-3.1-8B` | 1 200 / 2 610 | **48,2 %** | **48,1 %** | **36,3 %** |
| **Modèle V5 (Qwen)** | `Qwen3-8B` | 1 200 / 2 610 | 44,9 % | 45,5 % | 34,5 % |

**Détail F1 par classe sur M3ED (2 610 énoncés de test) :**
* **Modèle V4 (Llama-3.1-8B)** : `neutral` : 0,57 | `anger` : 0,53 | `sadness` : 0,43 | `surprise` : 0,40 | `joy` : 0,36 | `disgust` : 0,22 | `fear` : 0,03.
* **Modèle V5 (Qwen3-8B)** : `anger` : 0,56 | `neutral` : 0,50 | `sadness` : 0,41 | `surprise` : 0,40 | `disgust` : 0,28 | `joy` : 0,26 | `fear` : 0,00.

#### Explications des différences des résultats

* **Difficulté accrue de M3ED par rapport à MELD** : Les scores globaux sur M3ED sont inférieurs d'environ 15 à 19 points à ceux obtenus sur MELD (y compris dans le papier original d'UniMER : 56,9 % contre 69,9 %). Le dataset M3ED est composé de texte provenant de 56 série chinois de genre différent (drame, romance, etc). Cela explique en partie l'écart de performance avec MELD qui est focalisé sur une seule série. De plus M3ED peut avoir plusieurs labels sur une réplique par exemple `joy` et `surprise` alors que pour MELD dès qu'une réplique a des émotions ambigus alors elle a été retiré du dataset. Cela rend les différences entre les classes moins nette entre M3ED et MELD. De plus, l'échantillon de 1 200 énoncés ne représente ici que **6,9 % du jeu d'entraînement complet** (contre 12 % sur MELD), ce qui réduit drastiquement le nombre d'exemples disponibles pour les classes rares (`fear` chute à 0,03).
* **Pourquoi Llama-3.1-8B (V4) devance Qwen3-8B (V5) sur du chinois (+3,3 pts Acc, +1,8 pt mF1)** : Bien que Qwen3 soit nativement spécialisé sur le chinois, deux facteurs expliquent cet écart :
  1. *Absence de recalibrage des hyperparamètres* : V5 reprend à l'identique le réglage de V4 (`lr = 5e-5`, $\epsilon = 0.15$). Or Qwen3 réagit différemment à cette pondération, entraînant une sur-prédiction de `anger` (F1 de 0,56) au détriment de `neutral` (0,50 vs 0,57) et `joy` (0,26 vs 0,36).
  2. *Densité de tokenisation et alignement des prototypes* : Le vocabulaire chinois de Qwen3 compresse davantage l'information sémantique par token ; sur seulement 1 200 exemples (4 époques), la tête de *Class-Prototype Attention* initialisée aléatoirement dispose de moins d'itérations pour aligner ses vecteurs prototypes avec l'espace latent de Qwen3.

#### Conclusion des résultats sur M3ED

* **Portabilité cross-lingue** : L'architecture UniMER conserve sa capacité à extraire les émotions dominantes (`neutral`, `anger`, `sadness`) dans une langue non latine, atteignant **~85 % de la performance du papier UniMER** en utilisant moins de **7 % des données d'entraînement**.
* **Sensibilité aux hyperparamètres par famille de modèle** : Un LLM spécialisé dans la langue cible (`Qwen3-8B`) ne surpasse pas automatiquement un modèle généraliste (`Llama-3.1-8B`) en fine-tuning QLoRA sur petit échantillon ; chaque architecture nécessite un ajustement propre de son taux d'apprentissage et de sa régularisation.

---

### Étape 3 — Adaptation sur CMU-MOSI : Modèle V4 (MOSI) et comparaison avec DEVA

* **But de la démarche** : Transférer l'architecture UniMER (V4) vers le benchmark d'analyse de sentiments **CMU-MOSI** (2 199 segments issus de monologues YouTube : 1 284 train, 229 validation, 686 test) étudié dans l'article **DEVA**.
* **Mise en place et paramètres** :
  * **Transformation des labels** : Les scores continus de sentiment de MOSI (compris dans $[-3, +3]$) ont été discrétisés en **7 classes** (`np.clip(np.round(score), -3, 3) + 3` : `strongly_neg`, `neg`, `weakly_neg`, `neutral`, `weakly_pos`, `pos`, `strongly_pos`) afin d'exploiter la tête de classification et les 7 prototypes d'UniMER. Les métriques standard à 5 classes (`Acc-5`), binaires (`Acc-2` : `neg/non-neg` et `neg/pos` hors neutre) ainsi que les métriques continues (`MAE` et corrélation de Pearson `Corr`) sont dérivées des probabilités prédites.
  * **Contexte et entraînement** : Fenêtre contextuelle fixée à $k = 8$ segments précédents de la même vidéo YouTube, longueur max $1024$ tokens, entraînement sur l'intégralité du split officiel (**1 284 train / 229 validation / 686 test**), modèle `meta-llama/Llama-3.1-8B-Instruct` (167,8 M paramètres entraînables, 2,19 %), 4 époques, batch effectif 16 (`batch_size = 4`, `grad_accum = 4`), `lr = 5e-5` (LoRA) / `2e-4` (tête), *cosine scheduler* (warmup 6 %), pondération $\beta = 0.9985$, *label smoothing* ($\epsilon = 0.15$) et régularisation KL ($\lambda = 0.02$).
* **Résultats et comparaison avec l'article DEVA (CMU-MOSI)** :

| Modèle / Référence | Modalités | Acc-2 | Acc-5 | Acc-7 | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Papier DEVA (Complet)** | Texte + Audio + Vidéo | 84,40 / 86,29 % | 51,78 % | 46,32 % | 84,48 / 86,30 % |
| **Papier DEVA (w/o AV)** | Texte + Descriptions | 82,07 / 84,15 % | — | 43,29 % | 82,21 / 84,21 % |
| **Modèle V4 (MOSI, $k=8$)** | Texte seul | **87,61 / 88,26 %** | **59,04 %** | **51,90 %** | **87,64 / 88,33 %** |

**Métriques complémentaires sur CMU-MOSI (Test — 686 segments) :**
* **7 classes** : `wF1` = 52,1 % | `mF1` = 51,8 % (`strongly_neg` : 0,52 | `neg` : 0,63 | `weakly_neg` : 0,51 | `neutral` : 0,47 | `weakly_pos` : 0,43 | `pos` : 0,52 | `strongly_pos` : 0,54).
* **Régression continue (espérance des probabilités)** : `MAE` = **0,578** | Corrélation de Pearson (`Corr`) = **0,896**.

#### Différences méthodologiques avec DEVA

* **Unimodalité contextuelle vs Enrichissement multimodal** : L'architecture **DEVA** s'appuie sur un pipeline multimodal qui génère des descriptions textuelles des expressions faciales et de la prosodie audio avant de les fusionner avec le texte. À l'inverse, notre modèle **V4 (MOSI)** n'exploite ni signal audio/vidéo ni module de description intermédiaire : il travaille uniquement sur la transcription brute.
* **Prise en compte du fil argumentatif ($k = 8$)** : Là où les protocoles standards sur CMU-MOSI évaluent chaque segment indépendamment, nous fournissons les **$k = 8$ segments précédents** du même monologue YouTube. Cela permet d'avoir une meilleure profondeur d'information avant de classifié la réplique cible.
* **Classification ordinale par prototypes vs Régression directe** : Au lieu d'optimiser directement une erreur de régression (L1/MSE) sur l'échelle $[-3, +3]$, nous discrétisons la cible en 7 niveaux d'intensité associés aux 7 prototypes d'UniMER.

#### Conclusion des résultats sur CMU-MOSI

* **Supériorité sur le benchmark multimodal** : Bien qu'entraîné uniquement sur du texte, **V4 (MOSI)** surpasse nettement le modèle multimodal complet de DEVA sur toutes les métriques (`+1,97 pt` sur Acc-2, `+7,26 pts` sur Acc-5, `+5,58 pts` sur Acc-7) et affiche une très forte corrélation linéaire (`Corr = 0,896`, `MAE = 0,578`).
* **Adéquation entre nature du dataset et LLM contextuel** : Contrairement aux séries télévisées (MELD, M3ED) où l'émotion passe souvent par le non-verbal, CMU-MOSI est composé de critiques et monologues d'opinion sur YouTube où le locuteur verbalise explicitement son jugement. La combinaison d'un LLM moderne (`Llama-3.1-8B`), du contexte ($k = 8$) et du *Class-Prototype Attention Pooling* s'avère plus discriminante que l'ajout de modalités audio/vidéo bruitées.
* **Généralisation de l'architecture UniMER** : Ce transfert démontre que le mécanisme d'attention guidée par prototypes dépasse le cadre de la reconnaissance d'émotions discrètes et constitue un cadre générique efficace pour l'analyse de sentiments.

---

## Utilisation des Modèles Pré-entraînés (Hugging Face)

Les trois meilleurs modèles (**V4 MELD**, **V4 M3ED** et **V4 MOSI**) sont hébergés sur Hugging Face.
Voici la marche à suivre pour les chargers et les utiliser.

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Exécution des notebooks du dossier "chargement_et_eval"

Chaque notebooks télécharge automatiquement les poids depuis Hugging Face, reconstruit le module de *Class-Prototype Attention Pooling*, charge le jeu de test correspondant et affiche les métriques complètes (`Accuracy`, `wF1`, `mF1` et la matrice de confusion).

Pour M3ED il faut télécharger les données depuis le repo suivant : https://github.com/aim3-ruc/rucm3ed \
Puis mettre le dossier à la racine du projet. Comme ceci :

```text
chargement_et_eval/
├── eval_model_V4_llama3_M3ED_HF.ipynb
└── RUCM3ED/
    └── data
```


