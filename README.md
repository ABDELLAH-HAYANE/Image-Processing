# Segmentation d’images par K-means et Mean-Shift (OpenCV C++)

## 1. Description Générale

Ce projet propose une étude approfondie de la **segmentation d’images couleur** à l’aide de méthodes de clustering non supervisé :

- K-means via OpenCV  
- K-means implémenté manuellement  
- Mean-Shift  

La segmentation consiste à **regrouper les pixels d’une image en régions cohérentes** selon un critère (ici principalement la couleur).  

L’objectif du projet est triple :

1. Comprendre mathématiquement et algorithmiquement le fonctionnement des méthodes.
2. Comparer une implémentation bibliothèque (OpenCV) avec une implémentation manuelle.
3. Évaluer quantitativement les résultats grâce à une image de référence (*ground truth*).

---

## 2. Qu’est-ce que la segmentation d’image ?

Une image numérique est composée de pixels.  
Chaque pixel possède :

- Une position (x, y)
- Une couleur (R, G, B)

La segmentation consiste à :

> Regrouper les pixels similaires pour simplifier l’image et en extraire des régions homogènes.

Exemple simple :  
Dans une image contenant un ciel bleu et un bâtiment rouge, on souhaite que :

- Tous les pixels bleus appartiennent à un groupe.
- Tous les pixels rouges appartiennent à un autre groupe.

On transforme ainsi une image complexe en quelques régions principales.

---

## 3. Applications concrètes

La segmentation d’image est utilisée dans de nombreux domaines :

### 🔬 Imagerie médicale
- Détection de tumeurs
- Segmentation d’organes en IRM ou scanner
- Analyse automatique de cellules

### 🚗 Vision pour véhicules autonomes
- Détection de la route
- Identification des piétons
- Séparation des objets de l’arrière-plan

### 🛰️ Imagerie satellite
- Détection de zones urbaines
- Analyse agricole
- Cartographie automatique

### 🏭 Industrie
- Contrôle qualité
- Détection de défauts sur des pièces
- Tri automatique

### 📷 Traitement d’image artistique
- Simplification de photos
- Effets stylisés
- Réduction du bruit

---

## 4. Fonctionnalités du programme

- Segmentation par clustering couleur
- Implémentation complète du K-means (from scratch)
- Application de la méthode du coude
- Implémentation détaillée du Mean-Shift
- Comparaison visuelle organisée
- Évaluation quantitative automatique
- Sauvegarde du résultat Mean-Shift

---

## 5. Méthodes Implémentées

---

## 5.1 K-means (OpenCV)

Le K-means est un algorithme de clustering qui cherche à minimiser la variance intra-cluster.

### Principe simplifié

1. Choisir k centres.
2. Assigner chaque pixel au centre le plus proche.
3. Recalculer les centres comme moyenne des pixels assignés.
4. Répéter jusqu’à convergence.

Le programme utilise :

- Initialisation **K-means++**
- Critère d’arrêt basé sur :
  - Nombre maximal d’itérations
  - Seuil de convergence
- Plusieurs essais pour stabiliser le résultat

---

## 5.2 K-means Manuel

Cette version implémente entièrement l’algorithme sans utiliser `cv::kmeans`.

### Étapes détaillées :

1. Sélection aléatoire des centres initiaux.
2. Calcul de la distance euclidienne entre chaque pixel et chaque centre.
3. Attribution du pixel au cluster le plus proche.
4. Mise à jour des centres par moyenne.
5. Répétition sur un nombre fixe d’itérations.

### Intérêt pédagogique :

- Comprendre exactement ce que fait la bibliothèque.
- Observer l’influence de l’initialisation.
- Étudier la convergence.

---

## 5.3 Méthode du coude

Le programme teste automatiquement :

k = 1 à 20


Pour chaque valeur, il calcule l’erreur intra-cluster.

Le principe :

- Lorsque k augmente, l’erreur diminue.
- On cherche le point où la diminution devient moins significative.
- Ce point forme un “coude” sur la courbe.

Cela permet de choisir un nombre de clusters pertinent.

---

## 5.4 Mean-Shift

Contrairement au K-means, le Mean-Shift :

- Ne nécessite pas de choisir k.
- Cherche des modes dans la distribution des données.

### Fonctionnement :

Pour chaque pixel :

1. On définit une fenêtre spatiale (rayon hs).
2. On sélectionne les pixels proches en couleur (rayon hr).
3. On calcule la moyenne position + couleur.
4. On déplace le pixel vers cette moyenne.
5. On répète jusqu’à convergence.

Cette méthode est plus locale et souvent plus précise, mais plus coûteuse en calcul.

---

## 6. Évaluation de la segmentation

Si une image de référence (*ground truth*) est fournie, le programme calcule :

- VP (Vrais positifs)
- FP (Faux positifs)
- VN (Vrais négatifs)
- FN (Faux négatifs)

Puis :

- **Précision** : proportion des pixels prédits positifs qui sont corrects.
- **Recall** : proportion des pixels réellement positifs détectés.
- **F1-score** : compromis entre précision et recall.

Cela permet une comparaison objective entre les méthodes.

---

## 7. Pipeline d’exécution

Le programme effectue :

1. Chargement de l’image
2. K-means OpenCV
3. Évaluation (si ground truth)
4. Méthode du coude
5. K-means manuel
6. Évaluation
7. Mean-Shift
8. Évaluation
9. Comparaison finale des trois méthodes

---

## 8. Compilation


**Pré-requis**

Avant de compiler et d’exécuter le programme, assurez-vous de disposer des éléments suivants :

- **OpenCV 4.x** correctement installé sur votre système  
- Un **compilateur compatible C++17** (GCC, Clang ou MSVC récent recommandé)

Vous pouvez vérifier votre version de OpenCV avec :


```bash
pkg-config --modversion opencv4
```

## 9. Exemple d’utilisation
**🔹 Segmentation simple**
Exécution avec un nombre de clusters fixé :
```bash
./kmeans -i=texture3.png -k=2 --gt=texture3_VT.png

```
Explication des paramètres :
--input : image d’entrée à segmenter
--k : nombre de clusters pour le K-means

**🔹 Segmentation avec évaluation complète**
```bash
./kmeans -i=/Users/mac/Downloads/tpTI-v2026.1-2.0-rc5/data/images/texture3.png  -k=2  --gt=/Users/mac/Downloads/tpTI-v2026.1-2.0-rc5/data/images/texture3_VT.png

```

## 10.📊 Affichage à l’écran
Le programme affiche :
1. Image originale
2. Résultat K-means manuel
3. Résultat Mean-Shift
4. Comparaison finale organisée en grille

---

Cela permet une analyse visuelle immédiate des différences entre méthodes.

![Capture d’écran 2026-02-27 à 11.29.22.png](https://raw.githubusercontent.com/bucketio/img16/main/2026/02/27/1772188185879-f2a5e159-8e3a-4d56-897f-c66b1c73e278.png 'Bilan final et comparaison entre les différentes segmentations')

