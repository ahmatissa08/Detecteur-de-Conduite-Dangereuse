"""
Détecteur de Conduite Dangereuse & Distraction au Volant
Université Mundiapolis – Traitement des Données Multimédia
Prof. Benba Acharf

Architecture :
  - YOLOv8n  → détection "cell phone" (classe 67) et "bottle" (classe 39)
  - MediaPipe Hands → position des mains (zone virtuelle du volant)
  - Matrice de criticité → rétroaction sonore différenciée
  - UI OpenCV propre avec affichage des alertes en temps réel
"""

import cv2
import numpy as np
import mediapipe as mp
import time
import threading
import sys

# ── Import optionnel winsound (Windows) / beeper cross-platform ──────────────
try:
    import winsound
    def beep(freq, duration_ms):
        winsound.Beep(int(freq), int(duration_ms))
except ImportError:
    import os
    def beep(freq, duration_ms):
        # Linux/Mac : approximation via terminal bell ou silent
        os.system(f'play -nq -t alsa synth {duration_ms/1000:.2f} sine {freq} 2>/dev/null || true')

# ── Ultralytics YOLOv8 ────────────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("[WARN] ultralytics non installé. pip install ultralytics")

# ═════════════════════════════════════════════════════════════════════════════
# CONSTANTES & CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

# Classes YOLO ciblées (MS-COCO)
YOLO_CLASSES   = {67: "cell phone", 39: "bottle"}

# Zone virtuelle du volant : rectangle normalisé [x1, y1, x2, y2]
# Adapté pour une webcam standard (conducteur centré)
VOLANT_ZONE    = (0.25, 0.55, 0.75, 0.95)   # bas-centre de l'image

# Seuils de distance (pixels) téléphone ↔ visage
DIST_DANGER    = 120   # téléphone proche de la bouche/oreille

# Durée (s) main hors volant avant alerte "inattention"
DELAI_MAIN     = 1.5

# Matrice de criticité
CRITICITE = {
    "PHONE_EAR":  {"label": "TELEPHONE À L'OREILLE",  "niveau": 3,
                   "freq": 2200, "interval": 80,  "couleur": (0, 0, 255)},
    "PHONE_HAND": {"label": "TELEPHONE EN MAIN",      "niveau": 2,
                   "freq": 1400, "interval": 200, "couleur": (0, 100, 255)},
    "HAND_OFF":   {"label": "MAIN HORS VOLANT",       "niveau": 1,
                   "freq":  500, "interval": 600, "couleur": (0, 200, 255)},
    "OK":         {"label": "Conduite normale",        "niveau": 0,
                   "freq":    0, "interval": 0,   "couleur": (0, 220, 100)},
}

# ═════════════════════════════════════════════════════════════════════════════
# INITIALISATION
# ═════════════════════════════════════════════════════════════════════════════

mp_hands = mp.solutions.hands
mp_pose  = mp.solutions.pose
mp_draw  = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5
)

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,          # lite pour CPU ≥ 25 FPS
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

if YOLO_AVAILABLE:
    model = YOLO("yolov8n.pt")   # modèle ultra-léger CPU
    model.fuse()                 # fusion des couches pour vitesse


# ═════════════════════════════════════════════════════════════════════════════
# THREAD AUDIO – évite le blocage de la boucle principale
# ═════════════════════════════════════════════════════════════════════════════

class AudioThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.freq     = 0
        self.interval = 0
        self._stop    = threading.Event()
        self._lock    = threading.Lock()

    def set_alert(self, freq, interval):
        with self._lock:
            self.freq     = freq
            self.interval = interval

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            with self._lock:
                f, i = self.freq, self.interval
            if f > 0 and i > 0:
                try:
                    beep(f, min(i // 2, 150))
                except Exception:
                    pass
                time.sleep(i / 1000.0)
            else:
                time.sleep(0.05)

audio = AudioThread()
audio.start()


# ═════════════════════════════════════════════════════════════════════════════
# UTILITAIRES
# ═════════════════════════════════════════════════════════════════════════════

def dist_euclidienne(p1, p2):
    """Distance euclidienne entre deux points (x1,y1) et (x2,y2)."""
    return float(np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2))


def centre_bbox(bbox):
    """Centre d'une bounding box [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = bbox
    return ((x1+x2)//2, (y1+y2)//2)


def point_dans_zone(px, py, zone, w, h):
    """Vérifie si un point pixel est dans la zone normalisée."""
    zx1 = int(zone[0]*w); zy1 = int(zone[1]*h)
    zx2 = int(zone[2]*w); zy2 = int(zone[3]*h)
    return zx1 <= px <= zx2 and zy1 <= py <= zy2


def dessiner_ui(frame, etat, fps, phone_dist, main_off_sec, phone_boxes, main_positions):
    """Affiche l'UI de diagnostic sur le frame."""
    h, w = frame.shape[:2]
    info = CRITICITE[etat]

    # ── Fond semi-transparent barre du haut ──────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # ── Zone volant ──────────────────────────────────────────────────────
    zx1 = int(VOLANT_ZONE[0]*w); zy1 = int(VOLANT_ZONE[1]*h)
    zx2 = int(VOLANT_ZONE[2]*w); zy2 = int(VOLANT_ZONE[3]*h)
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (80, 80, 255), 1)
    cv2.putText(frame, "ZONE VOLANT", (zx1+4, zy1+16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 255), 1)

    # ── Bounding boxes téléphone ─────────────────────────────────────────
    for (x1,y1,x2,y2,label) in phone_boxes:
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0, 60, 255), 2)
        cv2.putText(frame, label, (x1, y1-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,60,255), 2)

    # ── Points mains ─────────────────────────────────────────────────────
    for (mx, my, dans_zone) in main_positions:
        col = (0, 220, 100) if dans_zone else (0, 50, 255)
        cv2.circle(frame, (mx, my), 10, col, -1)
        cv2.circle(frame, (mx, my), 12, (255,255,255), 1)

    # ── Bandeau alerte ───────────────────────────────────────────────────
    # Fond coloré si danger
    if info["niveau"] > 0:
        ov2 = frame.copy()
        cv2.rectangle(ov2, (0, h-70), (w, h), info["couleur"], -1)
        cv2.addWeighted(ov2, 0.35, frame, 0.65, 0, frame)
        # Clignotement texte
        if int(time.time()*3) % 2 == 0:
            cv2.putText(frame, f"⚠  {info['label']}", (20, h-22),
                        cv2.FONT_HERSHEY_DUPLEX, 0.9, info["couleur"], 2)

    # ── Métriques haut ───────────────────────────────────────────────────
    cv2.putText(frame, f"FPS: {fps:4.1f}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180,255,180), 2)
    cv2.putText(frame, f"NIVEAU: {info['niveau']}/3", (110, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, info["couleur"], 2)

    dist_txt = f"Dist phone-visage: {phone_dist:.0f}px" if phone_dist < 9999 else "Dist phone-visage: --"
    cv2.putText(frame, dist_txt, (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

    off_txt = f"Main hors volant: {main_off_sec:.1f}s / {DELAI_MAIN}s"
    col_off = (0,200,255) if main_off_sec > 0.5 else (200,200,200)
    cv2.putText(frame, off_txt, (w//2, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, col_off, 1)

    etat_txt = info["label"]
    cv2.putText(frame, etat_txt, (w - 10 - len(etat_txt)*10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, info["couleur"], 2)

    return frame


# ═════════════════════════════════════════════════════════════════════════════
# BOUCLE PRINCIPALE
# ═════════════════════════════════════════════════════════════════════════════

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERREUR] Impossible d'ouvrir la webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # État de la machine
    t_main_off     = None      # horodatage quand la main quitte la zone
    frame_count    = 0
    t_fps          = time.time()
    fps            = 0.0

    # Points visage (pose) pour ROI bouche/oreille
    LANDMARK_NOSE    = mp_pose.PoseLandmark.NOSE
    LANDMARK_L_EAR   = mp_pose.PoseLandmark.LEFT_EAR
    LANDMARK_R_EAR   = mp_pose.PoseLandmark.RIGHT_EAR
    LANDMARK_L_MOUTH = mp_pose.PoseLandmark.MOUTH_LEFT
    LANDMARK_R_MOUTH = mp_pose.PoseLandmark.MOUTH_RIGHT

    print("[INFO] Démarrage. Appuyez sur 'q' pour quitter.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame manquante, nouvelle tentative...")
            continue

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        frame_count += 1
        # ── FPS ─────────────────────────────────────────────────────────
        if frame_count % 15 == 0:
            fps = 15 / (time.time() - t_fps)
            t_fps = time.time()

        # ════════════════════════════════════════════════════════════════
        # 1. DÉTECTION YOLO (téléphone / bouteille)
        # ════════════════════════════════════════════════════════════════
        phone_boxes   = []   # [(x1,y1,x2,y2, label), ...]
        phone_centres = []

        if YOLO_AVAILABLE:
            try:
                results = model.predict(
                    source=frame,
                    classes=list(YOLO_CLASSES.keys()),
                    conf=0.40,
                    imgsz=320,         # résolution réduite → CPU rapide
                    verbose=False
                )
                for r in results:
                    for box in r.boxes:
                        cls = int(box.cls[0])
                        if cls in YOLO_CLASSES:
                            x1,y1,x2,y2 = [int(v) for v in box.xyxy[0]]
                            phone_boxes.append((x1,y1,x2,y2, YOLO_CLASSES[cls]))
                            phone_centres.append(centre_bbox((x1,y1,x2,y2)))
            except Exception as e:
                cv2.putText(frame, f"YOLO err: {e}", (10, h-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)

        # ════════════════════════════════════════════════════════════════
        # 2. ESTIMATION DE POSE (points visage)
        # ════════════════════════════════════════════════════════════════
        face_points = []   # pixels autour bouche / oreilles
        pose_res = pose.process(rgb)

        if pose_res.pose_landmarks:
            lm = pose_res.pose_landmarks.landmark
            for pid in [LANDMARK_NOSE, LANDMARK_L_EAR, LANDMARK_R_EAR,
                        LANDMARK_L_MOUTH, LANDMARK_R_MOUTH]:
                pt = lm[pid]
                if pt.visibility > 0.5:
                    face_points.append((int(pt.x*w), int(pt.y*h)))

        # ════════════════════════════════════════════════════════════════
        # 3. MEDIAPIPE HANDS (position des mains)
        # ════════════════════════════════════════════════════════════════
        hand_res = hands.process(rgb)
        main_positions = []  # [(px, py, dans_zone), ...]
        mains_dans_zone = 0

        if hand_res.multi_hand_landmarks:
            for hlm in hand_res.multi_hand_landmarks:
                # Poignet (landmark 0)
                wrist = hlm.landmark[0]
                mx, my = int(wrist.x*w), int(wrist.y*h)
                dans_zone = point_dans_zone(mx, my, VOLANT_ZONE, w, h)
                if dans_zone:
                    mains_dans_zone += 1
                main_positions.append((mx, my, dans_zone))

                mp_draw.draw_landmarks(frame, hlm, mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0,220,100), thickness=1, circle_radius=2),
                    mp_draw.DrawingSpec(color=(0,180,80), thickness=1))

        # ════════════════════════════════════════════════════════════════
        # 4. CALCUL DISTANCES & DÉCISION CRITICITÉ
        # ════════════════════════════════════════════════════════════════

        # Distance minimale téléphone ↔ points visage
        phone_dist = 9999.0
        if phone_centres and face_points:
            for pc in phone_centres:
                for fp in face_points:
                    d = dist_euclidienne(pc, fp)
                    if d < phone_dist:
                        phone_dist = d

        # Durée main hors volant
        nb_mains_detectees = len(main_positions)
        if nb_mains_detectees > 0 and mains_dans_zone == 0:
            if t_main_off is None:
                t_main_off = time.time()
        else:
            t_main_off = None

        main_off_sec = (time.time() - t_main_off) if t_main_off else 0.0

        # ── Matrice de criticité ──────────────────────────────────────
        if phone_dist < DIST_DANGER:
            etat = "PHONE_EAR"
        elif len(phone_centres) > 0:
            etat = "PHONE_HAND"
        elif main_off_sec >= DELAI_MAIN:
            etat = "HAND_OFF"
        else:
            etat = "OK"

        # ════════════════════════════════════════════════════════════════
        # 5. RÉTROACTION SONORE
        # ════════════════════════════════════════════════════════════════
        info = CRITICITE[etat]
        audio.set_alert(info["freq"], info["interval"])

        # ════════════════════════════════════════════════════════════════
        # 6. RENDU UI
        # ════════════════════════════════════════════════════════════════
        frame = dessiner_ui(frame, etat, fps, phone_dist,
                            main_off_sec, phone_boxes, main_positions)

        cv2.imshow("Détecteur Conduite Dangereuse – Mundiapolis", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ── Nettoyage ────────────────────────────────────────────────────────────
    audio.set_alert(0, 0)
    audio.stop()
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    pose.close()
    print("[INFO] Session terminée.")


if __name__ == "__main__":
    main()
