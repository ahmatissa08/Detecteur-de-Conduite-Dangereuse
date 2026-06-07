# Détecteur de Conduite Dangereuse & Distraction au Volant

**Module :** Traitement des Données Multimédia  
**Université :** Mundiapolis  
**Encadrant :** Prof. Benba Acharf  
**Année universitaire :** 2025 – 2026  

---

## Description

Système temps réel d'analyse du comportement du conducteur via webcam. Le module détecte trois types de danger et génère une alerte sonore proportionnelle au niveau de criticité détecté.

| Danger détecté | Mécanisme | Niveau |
|---|---|---|
| Téléphone à l'oreille / bouche | Distance euclidienne bbox YOLO ↔ points visage MediaPipe < 120 px | 3 — Critique |
| Téléphone visible en main | Bounding box YOLO détectée à l'écran | 2 — Élevé |
| Mains hors du volant > 1,5 s | Timer sur zone virtuelle (MediaPipe Hands) | 1 — Modéré |

---

## Prérequis

- Python 3.10 ou supérieur
- Webcam fonctionnelle (USB ou intégrée)
- Système d'exploitation : Windows (winsound), Linux ou macOS (voir note audio)

---

## Installation

```bash
# Cloner ou télécharger le projet
git clone https://github.com/ahmatissa08/Detecteur-de-Conduite-Dangereuse
cd driving-danger-detector

# Installer les dépendances
pip install ultralytics mediapipe opencv-python numpy
```

> **Note :** Au premier lancement, YOLOv8n télécharge automatiquement le fichier `yolov8n.pt` (~6 Mo). Une connexion internet est nécessaire pour ce premier téléchargement uniquement.

---

## Lancement

```bash
python driving_detector.py
```

Appuyer sur `q` pour quitter.

---

## Architecture du pipeline

```
Webcam (640×480)
      │
      ├──► YOLOv8n (imgsz=320)        → Bounding boxes téléphone / bouteille
      │
      ├──► MediaPipe Pose (Lite)       → 33 landmarks : oreilles (7,8), bouche (9,10), nez (0)
      │
      └──► MediaPipe Hands             → Poignet (landmark 0) → vérification zone volant
                    │
                    ▼
          Calcul distances + timer Δt
                    │
                    ▼
          Matrice de criticité (4 états)
                    │
          ┌─────────┴──────────┐
          ▼                    ▼
    Thread audio           UI OpenCV
  winsound.Beep()        cv2.putText()
```

---

## Matrice de criticité

```
Niveau 3 │ PHONE_EAR  │ dist(phone, visage) < 120 px   │ 2200 Hz · 80 ms  · ultra-rapide
Niveau 2 │ PHONE_HAND │ bbox téléphone détectée          │ 1400 Hz · 200 ms · rapide
Niveau 1 │ HAND_OFF   │ Δt_off ≥ 1.5 seconde            │  500 Hz · 600 ms · lent
Niveau 0 │ OK         │ toutes conditions fausses        │ silence
```

---

## Formules mathématiques clés

**Centre de la bounding box YOLO :**
```
C_phone = ( (x1 + x2) / 2 ,  (y1 + y2) / 2 )
```

**Distance euclidienne phone ↔ visage :**
```
d(A, B) = sqrt( (Ax - Bx)² + (Ay - By)² )
d_min   = min{ d(C_phone, Pi) | Pi ∈ {nez, oreille_G, oreille_D, bouche_G, bouche_D} }
```

**Zone virtuelle du volant (coordonnées normalisées) :**
```
VOLANT = { (x, y) | 0.25 ≤ x/W ≤ 0.75  et  0.55 ≤ y/H ≤ 0.95 }
```

**Timer main hors zone :**
```
Δt_off = t_actuel − t_début_sortie    (remis à zéro dès qu'une main revient)
```

**Estimation FPS :**
```
FPS ≈ 1 / (t_YOLO + t_Pose + t_Hands + t_logique + t_rendu)
    ≈ 1 / (12 + 8 + 6 + 1 + 2) ms  ≈  34 FPS
```

---

## Structure du code

```
driving_detector.py
│
├── Constantes & configuration
│     YOLO_CLASSES, VOLANT_ZONE, DIST_DANGER, DELAI_MAIN, CRITICITE
│
├── Initialisation des modèles
│     YOLO('yolov8n.pt') + model.fuse()
│     MediaPipe Hands  (max_num_hands=2)
│     MediaPipe Pose   (model_complexity=0)
│
├── class AudioThread(threading.Thread)
│     Thread daemon non-bloquant pour winsound.Beep()
│     threading.Lock() pour accès concurrent thread-safe
│
├── Fonctions utilitaires
│     dist_euclidienne(p1, p2)
│     centre_bbox(bbox)
│     point_dans_zone(px, py, zone, w, h)
│
├── dessiner_ui(frame, etat, fps, ...)
│     Overlay HUD, zone volant, bbox YOLO, points mains, bandeau alerte
│
└── main()
      Boucle principale : capture → YOLO → Pose → Hands → décision → rendu
```

---

## Optimisations CPU (≥ 25 FPS garanti)

| Optimisation | Gain estimé |
|---|---|
| `imgsz=320` au lieu de 640 | Surface d'inférence ÷ 4 → +40% FPS |
| `model.fuse()` | Fusion Conv+BatchNorm → +15% FPS |
| `model_complexity=0` (MediaPipe Lite) | 2× plus rapide que la version Full |
| Filtrage `classes=[67, 39]` | Évite le traitement de 80 classes COCO |
| Thread audio daemon | 0 ms d'impact sur la boucle principale |

---

## Paramètres configurables

Modifier les constantes en haut du fichier `driving_detector.py` :

```python
DIST_DANGER  = 120    # pixels — seuil téléphone à l'oreille
DELAI_MAIN   = 1.5    # secondes — délai avant alerte main hors volant
VOLANT_ZONE  = (0.25, 0.55, 0.75, 0.95)  # zone normalisée [x1, y1, x2, y2]

CRITICITE = {
    "PHONE_EAR":  {"freq": 2200, "interval": 80,  ...},
    "PHONE_HAND": {"freq": 1400, "interval": 200, ...},
    "HAND_OFF":   {"freq":  500, "interval": 600, ...},
}
```

---

## Compatibilité audio

| OS | Module audio | Statut |
|---|---|---|
| Windows | `winsound` (natif) | Fonctionnel |
| Linux | `os.system('play ...')` | Requiert `sox` : `sudo apt install sox` |
| macOS | `os.system('play ...')` | Requiert `sox` : `brew install sox` |

Pour une compatibilité cross-platform complète, remplacer `winsound` par `pygame.mixer` :

```bash
pip install pygame
```

---

## Dépendances

```
opencv-python    >= 4.8
mediapipe        >= 0.10
ultralytics      >= 8.0
numpy            >= 1.24
```

---

## Limitations connues

- La zone du volant est fixe — elle ne s'adapte pas automatiquement à la position du conducteur.
- `winsound` est natif Windows uniquement (voir section compatibilité audio).
- La détection YOLO est désactivée silencieusement si `ultralytics` n'est pas installé.
- Performances variables selon la luminosité et la résolution de la webcam.

---

## Perspectives d'évolution

- Interface graphique moderne avec **CustomTkinter**
- Export des événements en fichier **CSV horodaté**
- Détection de somnolence via l'Eye Aspect Ratio (**EAR < 0.25**)
- Calibration dynamique de la zone du volant au démarrage
- Intégration IoT : envoi SMS via API **Twilio** en cas d'alerte critique
- Portage embarqué sur **Raspberry Pi 4**

---

## Références

1. Jocher, G. et al. (2023). *YOLOv8 by Ultralytics*. https://github.com/ultralytics/ultralytics
2. Lugaresi, C. et al. (2019). *MediaPipe: A Framework for Building Perception Pipelines*. arXiv:1906.08172
3. Redmon, J. & Farhadi, A. (2018). *YOLOv3: An Incremental Improvement*. arXiv:1804.02767
4. Bradski, G. (2000). *The OpenCV Library*. Dr. Dobb's Journal of Software Tools.
