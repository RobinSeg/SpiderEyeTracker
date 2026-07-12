"""
Spidey Eyes Tracker
====================
Capture ta webcam, suit CHAQUE oeil independamment (ouverture des
paupieres + direction du regard) via MediaPipe Face Landmarker (Tasks API
+ blendshapes), et affiche en temps reel deux "lentilles" animees facon
masque Spider-Man qui reagissent independamment l'une de l'autre.

Une deuxieme fenetre (OpenCV) affiche en permanence ta webcam avec le
squelette des yeux/paupieres detecte, a cote de la fenetre principale.

Installation :
    pip install opencv-python mediapipe pygame numpy

Lancement :
    python spidey_eyes.py

Au premier lancement, le script telecharge automatiquement le modele
"face_landmarker.task" (~4 Mo). Connexion internet necessaire la 1ere fois.

Touches (fenetre principale active) :
    ESC ou fermer la fenetre  -> quitter
    D                         -> afficher/masquer la fenetre de debug
    P                         -> afficher dans la console les scores bruts
"""

import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import pygame

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
WIN_W, WIN_H = 900, 450
BG_COLOR = (12, 12, 15)
LENS_COLOR = (235, 235, 235)
OUTLINE_COLOR = (8, 8, 8)
CAM_INDEX = 0

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

SMOOTH_OPENNESS = 0.35
SMOOTH_GAZE = 0.45

# Si le regard semble inverse, passe ces valeurs a -1.
GAZE_X_SIGN = -1
GAZE_Y_SIGN = -1

PRINT_DEBUG = False

# Positionnement des fenetres a l'ecran (pygame a gauche, debug a droite)
WIN_POS_X, WIN_POS_Y = 60, 60

# Anneaux de contour des yeux (indices MediaPipe Face Mesh, 478 points)
LEFT_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("Telechargement du modele face_landmarker.task (premiere utilisation)...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print("Modele telecharge ->", MODEL_PATH)


def blendshapes_to_dict(face_blendshapes):
    if not face_blendshapes:
        return {}
    return {c.category_name: c.score for c in face_blendshapes[0]}


class Smoother:
    def __init__(self, alpha, initial=0.0):
        self.alpha = alpha
        self.value = initial
        self.initialized = False

    def update(self, new_value):
        if not self.initialized:
            self.value = new_value
            self.initialized = True
        else:
            self.value = self.alpha * self.value + (1 - self.alpha) * new_value
        return self.value


def spidey_eye_points(cx, cy, width, height_scale, gaze_x, gaze_y, mirror=1):
    half_w = width / 2
    max_h = width * 0.65
    steps = 20
    top_pts, bottom_pts = [], []
    peak_shift = max(-0.3, min(0.3, gaze_x * 0.35)) * mirror

    for i in range(steps + 1):
        t = i / steps
        x = cx + mirror * (-half_w + t * width)

        peak_t = 0.5 + peak_shift
        d = abs(t - peak_t)
        profile = max(0.0, 1 - (d / 0.6) ** 1.6)
        asym_top = 1.0 - 0.15 * t

        top_y = cy - max_h * height_scale * profile * asym_top - gaze_y * 8

        bottom_profile = max(0.0, 1 - (d / 0.75) ** 1.8)
        bottom_y = cy + max_h * height_scale * 0.55 * bottom_profile - gaze_y * 8

        top_pts.append((x, top_y))
        bottom_pts.append((x, bottom_y))

    return top_pts + bottom_pts[::-1]


def draw_eye(surface, cx, cy, width, height_scale, gaze_x, gaze_y, mirror):
    height_scale = max(0.03, height_scale)
    pts = spidey_eye_points(cx, cy, width, height_scale, gaze_x, gaze_y, mirror)
    if len(pts) >= 3:
        pygame.draw.polygon(surface, LENS_COLOR, pts)
        pygame.draw.polygon(surface, OUTLINE_COLOR, pts, width=4)


def draw_debug_overlay(frame, landmarks, w, h, info_text):
    dbg = frame.copy()

    def ring_pts(ring):
        return [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in ring]

    for ring, color in [(LEFT_EYE_RING, (0, 255, 0)), (RIGHT_EYE_RING, (0, 200, 255))]:
        pts = ring_pts(ring)
        cv2.polylines(dbg, [np_array(pts)], isClosed=True, color=color, thickness=1)
        for p in pts:
            cv2.circle(dbg, p, 2, color, -1)

    for iris, color in [(LEFT_IRIS, (0, 0, 255)), (RIGHT_IRIS, (255, 0, 0))]:
        pts = ring_pts(iris)
        cx = int(sum(p[0] for p in pts) / len(pts))
        cy = int(sum(p[1] for p in pts) / len(pts))
        cv2.circle(dbg, (cx, cy), 3, color, -1)

    cv2.putText(dbg, info_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(dbg, "Vert = oeil droit reel | Cyan = oeil gauche reel", (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return dbg


def np_array(pts):
    import numpy as np
    return np.array(pts, dtype=np.int32)


def main():
    global PRINT_DEBUG

    ensure_model()

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=False,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Impossible d'ouvrir la webcam (index", CAM_INDEX, ")")
        return

    os.environ['SDL_VIDEO_WINDOW_POS'] = f"{WIN_POS_X},{WIN_POS_Y}"
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("Spidey Eyes Tracker")
    clock = pygame.time.Clock()

    # Etat independant par oeil (reel gauche / reel droit)
    smooth_open_l = Smoother(SMOOTH_OPENNESS, initial=1.0)
    smooth_open_r = Smoother(SMOOTH_OPENNESS, initial=1.0)
    smooth_gx_l = Smoother(SMOOTH_GAZE, initial=0.0)
    smooth_gx_r = Smoother(SMOOTH_GAZE, initial=0.0)
    smooth_gy_l = Smoother(SMOOTH_GAZE, initial=0.0)
    smooth_gy_r = Smoother(SMOOTH_GAZE, initial=0.0)

    debug_window = True
    debug_positioned = False
    running = True
    start_time = time.time()

    while running:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        open_l = smooth_open_l.value
        open_r = smooth_open_r.value
        gx_l = smooth_gx_l.value
        gx_r = smooth_gx_r.value
        gy_l = smooth_gy_l.value
        gy_r = smooth_gy_r.value

        bs = blendshapes_to_dict(result.face_blendshapes)

        if bs:
            blink_l = bs.get("eyeBlinkLeft", 0.0)
            blink_r = bs.get("eyeBlinkRight", 0.0)
            squint_l = bs.get("eyeSquintLeft", 0.0)
            squint_r = bs.get("eyeSquintRight", 0.0)
            wide_l = bs.get("eyeWideLeft", 0.0)
            wide_r = bs.get("eyeWideRight", 0.0)

            raw_open_l = max(0.0, min(1.6, 1.0 - blink_l - 0.4 * squint_l + 0.6 * wide_l))
            raw_open_r = max(0.0, min(1.6, 1.0 - blink_r - 0.4 * squint_r + 0.6 * wide_r))

            look_in_l = bs.get("eyeLookInLeft", 0.0)
            look_out_l = bs.get("eyeLookOutLeft", 0.0)
            look_in_r = bs.get("eyeLookInRight", 0.0)
            look_out_r = bs.get("eyeLookOutRight", 0.0)
            look_up_l = bs.get("eyeLookUpLeft", 0.0)
            look_down_l = bs.get("eyeLookDownLeft", 0.0)
            look_up_r = bs.get("eyeLookUpRight", 0.0)
            look_down_r = bs.get("eyeLookDownRight", 0.0)

            raw_gx_l = max(-1.0, min(1.0, (look_in_l - look_out_l) * GAZE_X_SIGN))
            raw_gx_r = max(-1.0, min(1.0, (look_out_r - look_in_r) * GAZE_X_SIGN))
            raw_gy_l = max(-1.0, min(1.0, (look_down_l - look_up_l) * GAZE_Y_SIGN))
            raw_gy_r = max(-1.0, min(1.0, (look_down_r - look_up_r) * GAZE_Y_SIGN))

            open_l = smooth_open_l.update(raw_open_l)
            open_r = smooth_open_r.update(raw_open_r)
            gx_l = smooth_gx_l.update(raw_gx_l)
            gx_r = smooth_gx_r.update(raw_gx_r)
            gy_l = smooth_gy_l.update(raw_gy_l)
            gy_r = smooth_gy_r.update(raw_gy_r)

            if PRINT_DEBUG:
                print(f"[gauche] open={open_l:.2f} gx={gx_l:.2f} gy={gy_l:.2f}  "
                      f"[droit] open={open_r:.2f} gx={gx_r:.2f} gy={gy_r:.2f}")

            if debug_window and result.face_landmarks:
                info = f"G open:{open_l:.2f} gx:{gx_l:.2f} | D open:{open_r:.2f} gx:{gx_r:.2f}"
                dbg = draw_debug_overlay(frame, result.face_landmarks[0], w, h, info)
                cv2.imshow("Camera + Detection", dbg)
                if not debug_positioned:
                    cv2.moveWindow("Camera + Detection", WIN_POS_X + WIN_W + 20, WIN_POS_Y)
                    debug_positioned = True

        elif debug_window:
            cv2.imshow("Camera + Detection", frame)
            if not debug_positioned:
                cv2.moveWindow("Camera + Detection", WIN_POS_X + WIN_W + 20, WIN_POS_Y)
                debug_positioned = True

        # --- Rendu Pygame : oeil ecran-gauche = oeil REEL droit (effet miroir),
        #     oeil ecran-droit = oeil REEL gauche ---
        screen.fill(BG_COLOR)
        eye_w = 240
        draw_eye(screen, WIN_W // 2 - 160, WIN_H // 2, eye_w, open_r, gx_r, gy_r, mirror=1)
        draw_eye(screen, WIN_W // 2 + 160, WIN_H // 2, eye_w, open_l, gx_l, gy_l, mirror=-1)
        pygame.display.flip()
        clock.tick(30)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_d:
                    debug_window = not debug_window
                    if not debug_window:
                        cv2.destroyWindow("Camera + Detection")
                        debug_positioned = False
                elif event.key == pygame.K_p:
                    PRINT_DEBUG = not PRINT_DEBUG
                    print("Debug console:", "ON" if PRINT_DEBUG else "OFF")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == "__main__":
    main()
