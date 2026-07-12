"""
Spidey Eyes Tracker
====================
Appli complete : capture ta webcam, suit CHAQUE oeil INDEPENDAMMENT
(paupieres + regard), les sourcils et le haut des joues via MediaPipe Face
Landmarker (Tasks API + blendshapes), et affiche en temps reel deux
"lentilles" animees facon masque Spider-Man.

Fonctionnalites :
  - Detection independante oeil gauche / oeil droit.
  - Detection des sourcils et du haut des joues.
  - Calibrage personnel GLOBAL (C) ou PAR OEIL (1 = oeil gauche, 2 = oeil
    droit) : mesure ton oeil grand ouvert puis ferme, sauvegarde et
    recharge automatiquement.
  - Deuxieme fenetre (OpenCV) TOUJOURS visible a cote, montrant la webcam
    avec le squelette detecte (yeux, sourcils, joues).
  - Definition d'un squelette d'image DEPUIS L'APPLI (K) : la camera
    mesure d'abord la forme reelle de tes yeux, propose un placement de
    depart des 4 points sur TON image, puis tu ajustes ces points a la
    souris (glisser-deposer) avant de sauvegarder.
  - Mode d'affichage IMAGE activable/desactivable (I) : bascule entre la
    forme vectorielle et TON image deformee en temps reel.
  - Camera activable/desactivable (V) : met le tracking en pause (les yeux
    restent figes) sans fermer l'appli.

Installation :
    pip install opencv-python mediapipe pygame numpy

Lancement :
    python spidey_eyes.py

Touches :
    ESC   quitter
    D     afficher/masquer la fenetre de debug
    P     scores bruts en console
    C     calibrer les DEUX yeux (ouvert puis ferme)
    1     calibrer l'oeil GAUCHE uniquement
    2     calibrer l'oeil DROIT uniquement
    K     definir/redefinir le squelette d'image (assiste par camera)
    I     activer/desactiver le mode image (si un squelette existe)
    V     activer/desactiver la camera (pause du tracking)
"""

import os
import json
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import pygame

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
WIN_W, WIN_H = 900, 480
BG_COLOR = (12, 12, 15)
LENS_COLOR = (235, 235, 235)
OUTLINE_COLOR = (8, 8, 8)
BROW_COLOR = (30, 30, 30)
CAM_INDEX = 0
DEBUG_WIN_NAME = "Camera + Detection"

MODEL_PATH = os.path.join(SCRIPT_DIR, "face_landmarker.task")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
SKELETON_CONFIG_PATH = os.path.join(SCRIPT_DIR, "eye_skeleton.json")
CALIBRATION_PATH = os.path.join(SCRIPT_DIR, "eye_calibration.json")

SMOOTH_OPENNESS = 0.35
SMOOTH_GAZE = 0.45
SMOOTH_BROW = 0.4
SMOOTH_CHEEK = 0.4

GAZE_X_SIGN = 1
GAZE_Y_SIGN = 1

PRINT_DEBUG = False
WIN_POS_X, WIN_POS_Y = 60, 60
CALIB_PHASE_SECONDS = 3.0

DEFAULT_CALIBRATION = {
    "left": {"min": 0.0, "max": 1.0},
    "right": {"min": 0.0, "max": 1.0},
}

LEFT_EYE_RING = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE_RING = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYEBROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
RIGHT_EYEBROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LEFT_CHEEK = [280, 330, 347]
RIGHT_CHEEK = [50, 101, 118]

POINT_ORDER = ["left", "top", "right", "bottom"]
POINT_COLORS = {"left": (0, 255, 0), "top": (0, 200, 255), "right": (0, 0, 255), "bottom": (255, 0, 255)}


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


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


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


# ----------------------------------------------------------------------
# Calibrage personnel (yeux grand ouverts / yeux fermes), global ou par oeil
# ----------------------------------------------------------------------
def load_calibration():
    if os.path.exists(CALIBRATION_PATH):
        try:
            with open(CALIBRATION_PATH) as f:
                data = json.load(f)
            if "left" in data and "right" in data:
                print("Calibrage charge ->", CALIBRATION_PATH)
                return data
        except Exception as e:
            print("Erreur de lecture du calibrage :", e)
    return dict(DEFAULT_CALIBRATION)


def save_calibration(calib):
    with open(CALIBRATION_PATH, "w") as f:
        json.dump(calib, f, indent=2)
    print("Calibrage sauvegarde ->", CALIBRATION_PATH)


def apply_calibration(raw_value, calib_side):
    lo, hi = calib_side["min"], calib_side["max"]
    if hi - lo < 1e-3:
        return clamp(raw_value, 0.0, 1.6)
    val = (raw_value - lo) / (hi - lo)
    return clamp(val, 0.0, 1.6)


# ----------------------------------------------------------------------
# Rendu vectoriel (mode par defaut)
# ----------------------------------------------------------------------
def spidey_eye_points(cx, cy, width, height_scale, gaze_x, gaze_y, mirror=1):
    half_w = width / 2
    max_h = width * 0.65
    steps = 20
    top_pts, bottom_pts = [], []
    peak_shift = clamp(gaze_x * 0.35, -0.3, 0.3) * mirror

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


def draw_eye_vector(surface, cx, cy, width, height_scale, gaze_x, gaze_y, mirror):
    height_scale = max(0.03, height_scale)
    pts = spidey_eye_points(cx, cy, width, height_scale, gaze_x, gaze_y, mirror)
    if len(pts) >= 3:
        pygame.draw.polygon(surface, LENS_COLOR, pts)
        pygame.draw.polygon(surface, OUTLINE_COLOR, pts, width=4)


def draw_eyebrow(surface, cx, cy, width, brow_height, brow_tilt, mirror):
    half_w = width * 0.55
    base_y = cy - width * 0.55 - brow_height * 22
    steps = 12
    pts = []
    for i in range(steps + 1):
        t = i / steps
        x = cx + mirror * (-half_w + t * width)
        arch = np.sin(t * np.pi) * (10 + brow_height * 6)
        tilt = (t - 0.5) * brow_tilt * mirror * -14
        y = base_y - arch + tilt
        pts.append((x, y))
    if len(pts) >= 2:
        pygame.draw.lines(surface, BROW_COLOR, False, pts, width=8)


# ----------------------------------------------------------------------
# Rendu par image (mode "squelette perso", optionnel)
# ----------------------------------------------------------------------
def load_skeleton():
    if not os.path.exists(SKELETON_CONFIG_PATH):
        return None
    try:
        with open(SKELETON_CONFIG_PATH) as f:
            cfg = json.load(f)
        img_path = cfg["image_path"]
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print("Squelette defini mais image introuvable :", img_path)
            return None
        if img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        p = cfg["points"]
        src = np.array([p["left"], p["top"], p["right"], p["bottom"]], dtype=np.float32)
        w = img.shape[1]
        img_flipped = cv2.flip(img, 1)
        src_flipped = src.copy()
        src_flipped[:, 0] = w - src_flipped[:, 0]
        print("Squelette d'image charge ->", img_path)
        return {"img": img, "img_flipped": img_flipped, "src": src, "src_flipped": src_flipped}
    except Exception as e:
        print("Erreur de chargement du squelette :", e)
        return None


def compute_dst_quad(cx, cy, width, height_scale, gaze_x, gaze_y, mirror):
    half_w = width / 2
    max_h = width * 0.65
    peak_shift = clamp(gaze_x * 0.35, -0.3, 0.3) * mirror
    peak_t = 0.5 + peak_shift
    x_left = cx - mirror * half_w
    x_right = cx + mirror * half_w
    x_peak = cx + mirror * (-half_w + peak_t * width)
    y_center = cy - gaze_y * 8
    y_top = cy - max_h * height_scale * 0.9 - gaze_y * 8
    y_bottom = cy + max_h * height_scale * 0.5 - gaze_y * 8
    return [(x_left, y_center), (x_peak, y_top), (x_right, y_center), (x_peak, y_bottom)]


def draw_eye_image(surface, skeleton, cx, cy, width, height_scale, gaze_x, gaze_y, mirror):
    height_scale = max(0.03, height_scale)
    dst = compute_dst_quad(cx, cy, width, height_scale, gaze_x, gaze_y, mirror)
    xs = [p[0] for p in dst]
    ys = [p[1] for p in dst]
    pad = 10
    x0, y0 = min(xs) - pad, min(ys) - pad
    x1, y1 = max(xs) + pad, max(ys) + pad
    ow, oh = int(x1 - x0), int(y1 - y0)
    if ow <= 0 or oh <= 0:
        return
    dst_local = np.array([(p[0] - x0, p[1] - y0) for p in dst], dtype=np.float32)
    src_pts = skeleton["src_flipped"] if mirror == -1 else skeleton["src"]
    img = skeleton["img_flipped"] if mirror == -1 else skeleton["img"]
    try:
        M = cv2.getPerspectiveTransform(src_pts, dst_local)
        warped = cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_TRANSPARENT)
        warped = np.ascontiguousarray(warped)
        surf = pygame.image.frombuffer(warped.tobytes(), (ow, oh), "BGRA")
        surface.blit(surf, (int(x0), int(y0)))
    except Exception:
        draw_eye_vector(surface, cx, cy, width, height_scale, gaze_x, gaze_y, mirror)


def draw_eye(surface, skeleton, use_image, cx, cy, width, height_scale, gaze_x, gaze_y, mirror):
    if use_image and skeleton is not None:
        draw_eye_image(surface, skeleton, cx, cy, width, height_scale, gaze_x, gaze_y, mirror)
    else:
        draw_eye_vector(surface, cx, cy, width, height_scale, gaze_x, gaze_y, mirror)


# ----------------------------------------------------------------------
# Debug overlay (fenetre camera, toujours visible)
# ----------------------------------------------------------------------
def draw_debug_overlay(frame, landmarks, w, h, info_lines):
    dbg = frame.copy()

    def ring_pts(ring):
        return [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in ring]

    for ring, color in [(LEFT_EYE_RING, (0, 255, 0)), (RIGHT_EYE_RING, (0, 200, 255))]:
        pts = ring_pts(ring)
        cv2.polylines(dbg, [np.array(pts, dtype=np.int32)], isClosed=True, color=color, thickness=1)
        for p in pts:
            cv2.circle(dbg, p, 2, color, -1)

    for iris, color in [(LEFT_IRIS, (0, 0, 255)), (RIGHT_IRIS, (255, 0, 0))]:
        pts = ring_pts(iris)
        cx = int(sum(p[0] for p in pts) / len(pts))
        cy = int(sum(p[1] for p in pts) / len(pts))
        cv2.circle(dbg, (cx, cy), 3, color, -1)

    for brow, color in [(LEFT_EYEBROW, (0, 255, 255)), (RIGHT_EYEBROW, (255, 255, 0))]:
        pts = ring_pts(brow)
        cv2.polylines(dbg, [np.array(pts, dtype=np.int32)], isClosed=False, color=color, thickness=2)

    for cheek, color in [(LEFT_CHEEK, (255, 0, 255)), (RIGHT_CHEEK, (255, 128, 0))]:
        pts = ring_pts(cheek)
        for p in pts:
            cv2.circle(dbg, p, 3, color, -1)

    y0 = 25
    for line in info_lines:
        cv2.putText(dbg, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        y0 += 20

    cv2.putText(dbg, "Vert/Cyan=yeux  Jaune/Cyan clair=sourcils  Magenta/Orange=joues",
                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return dbg


def draw_calib_banner_cv(frame, text, seconds_left):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h // 2 - 40), (w, h // 2 + 40), (0, 0, 0), -1)
    frame2 = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    cv2.putText(frame2, text, (20, h // 2 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame2, f"{seconds_left:.1f} s", (20, h // 2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    return frame2


def draw_calib_banner_pygame(surface, font, text, seconds_left):
    overlay = pygame.Surface((WIN_W, 90), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 160))
    surface.blit(overlay, (0, WIN_H // 2 - 45))
    txt1 = font.render(text, True, (255, 255, 0))
    txt2 = font.render(f"{seconds_left:.1f} s", True, (255, 255, 0))
    surface.blit(txt1, (WIN_W // 2 - txt1.get_width() // 2, WIN_H // 2 - 35))
    surface.blit(txt2, (WIN_W // 2 - txt2.get_width() // 2, WIN_H // 2 + 5))


# ----------------------------------------------------------------------
# Definition du squelette d'image, assistee par camera (touche K)
# ----------------------------------------------------------------------
def capture_eye_ratio(cap, landmarker, start_time, seconds=2.0):
    """Mesure le ratio hauteur/largeur reel de tes yeux via la camera."""
    samples = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, ts)
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            for ring in (LEFT_EYE_RING, RIGHT_EYE_RING):
                xs = [lm[i].x * w for i in ring]
                ys = [lm[i].y * h for i in ring]
                bw = max(xs) - min(xs)
                bh = max(ys) - min(ys)
                if bw > 1:
                    samples.append(bh / bw)
        remaining = max(0.0, t_end - time.time())
        disp = draw_calib_banner_cv(frame, "Mesure de la forme de tes yeux...", remaining)
        cv2.imshow(DEBUG_WIN_NAME, disp)
        cv2.waitKey(1)
    if samples:
        return float(np.median(samples))
    return 0.5


def auto_place_points(img_bgra, ratio):
    """Propose un placement initial des 4 points bases sur la zone non-
    transparente de l'image et le ratio hauteur/largeur reel detecte."""
    alpha = img_bgra[:, :, 3]
    ys, xs = np.where(alpha > 10)
    h, w = img_bgra.shape[:2]
    if len(xs) == 0:
        bbox_left, bbox_right, bbox_top, bbox_bottom = 0, w - 1, 0, h - 1
    else:
        bbox_left, bbox_right = int(xs.min()), int(xs.max())
        bbox_top, bbox_bottom = int(ys.min()), int(ys.max())

    bw = max(1, bbox_right - bbox_left)
    bh = max(1, bbox_bottom - bbox_top)
    cx = (bbox_left + bbox_right) / 2
    cy = (bbox_top + bbox_bottom) / 2
    half_w = bw / 2
    half_h = min(bh / 2, half_w * ratio) if ratio > 0 else bh / 2
    if half_h <= 1:
        half_h = bh / 2

    return {
        "left": [cx - half_w, cy],
        "right": [cx + half_w, cy],
        "top": [cx, cy - half_h],
        "bottom": [cx, cy + half_h],
    }


def interactive_edit_points(img_bgra, points, window_name="Ajuste les points (glisser-deposer)"):
    h, w = img_bgra.shape[:2]
    bg = np.full((h, w, 3), 60, dtype=np.uint8)
    state = {"dragging": None}
    initial_points = {k: list(v) for k, v in points.items()}

    def composite():
        alpha = img_bgra[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img_bgra[:, :, :3].astype(np.float32)
        comp = (rgb * alpha + bg.astype(np.float32) * (1 - alpha)).astype(np.uint8)
        disp = comp.copy()
        pts_list = [points[k] for k in POINT_ORDER]
        cv2.polylines(disp, [np.array(pts_list, dtype=np.int32)], isClosed=True, color=(255, 255, 255), thickness=1)
        for k in POINT_ORDER:
            p = points[k]
            cv2.circle(disp, (int(p[0]), int(p[1])), 8, POINT_COLORS[k], -1)
        cv2.putText(disp, "Glisse les points. S=sauver  R=reset  Q=annuler",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        return disp

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            best_k, best_d = None, 1e9
            for k in POINT_ORDER:
                p = points[k]
                d = (p[0] - x) ** 2 + (p[1] - y) ** 2
                if d < best_d:
                    best_d, best_k = d, k
            if best_d < 900:  # rayon d'accroche ~30px
                state["dragging"] = best_k
        elif event == cv2.EVENT_MOUSEMOVE:
            if state["dragging"] is not None:
                points[state["dragging"]] = [x, y]
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = None

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    result = None
    while True:
        cv2.imshow(window_name, composite())
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord('q')):
            result = None
            break
        elif key == ord('r'):
            for k in POINT_ORDER:
                points[k] = list(initial_points[k])
        elif key == ord('s'):
            result = {k: [int(points[k][0]), int(points[k][1])] for k in POINT_ORDER}
            break

    cv2.destroyWindow(window_name)
    return result


def run_define_skeleton(cap, landmarker, start_time):
    print("\n--- Definition du squelette d'image ---")
    path = input("Chemin de l'image a utiliser (PNG transparent recommande) : ").strip().strip('"')
    if not path or not os.path.exists(path):
        print("Chemin invalide, annule.")
        return False

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print("Impossible de lire cette image.")
        return False
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        alpha_channel = np.full(img.shape[:2], 255, dtype=np.uint8)
        img = np.dstack([img, alpha_channel])

    print("Regarde la camera, mesure de la forme de tes yeux (2 secondes)...")
    ratio = capture_eye_ratio(cap, landmarker, start_time, seconds=2.0)
    print(f"Ratio hauteur/largeur detecte sur tes yeux : {ratio:.2f}")

    points = auto_place_points(img, ratio)
    print("Placement initial propose. Ajuste les points a la souris si besoin.")
    final_points = interactive_edit_points(img, points)

    if final_points is None:
        print("Definition annulee, rien n'a ete sauvegarde.")
        return False

    cfg = {"image_path": os.path.abspath(path), "points": final_points}
    with open(SKELETON_CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)
    print("Squelette sauvegarde ->", SKELETON_CONFIG_PATH)
    return True


def main():
    global PRINT_DEBUG

    ensure_model()
    skeleton = load_skeleton()
    calib = load_calibration()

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
    font = pygame.font.SysFont(None, 34)
    small_font = pygame.font.SysFont(None, 22)

    smooth_open_l = Smoother(SMOOTH_OPENNESS, initial=1.0)
    smooth_open_r = Smoother(SMOOTH_OPENNESS, initial=1.0)
    smooth_gx_l = Smoother(SMOOTH_GAZE, initial=0.0)
    smooth_gx_r = Smoother(SMOOTH_GAZE, initial=0.0)
    smooth_gy_l = Smoother(SMOOTH_GAZE, initial=0.0)
    smooth_gy_r = Smoother(SMOOTH_GAZE, initial=0.0)
    smooth_brow_h_l = Smoother(SMOOTH_BROW, initial=0.0)
    smooth_brow_h_r = Smoother(SMOOTH_BROW, initial=0.0)
    smooth_brow_t_l = Smoother(SMOOTH_BROW, initial=0.0)
    smooth_brow_t_r = Smoother(SMOOTH_BROW, initial=0.0)
    smooth_cheek_l = Smoother(SMOOTH_CHEEK, initial=0.0)
    smooth_cheek_r = Smoother(SMOOTH_CHEEK, initial=0.0)

    debug_window = True
    debug_positioned = False
    camera_enabled = True
    image_mode_enabled = skeleton is not None
    running = True
    start_time = time.time()

    # --- Etat du calibrage ---
    calib_state = "normal"  # normal | open | closed
    calib_target = "both"   # both | left | right
    calib_timer_end = 0.0
    calib_samples = {"open": {"left": [], "right": []}, "closed": {"left": [], "right": []}}

    def start_calibration(target):
        nonlocal calib_state, calib_target, calib_timer_end, calib_samples
        calib_state = "open"
        calib_target = target
        calib_timer_end = time.time() + CALIB_PHASE_SECONDS
        calib_samples = {"open": {"left": [], "right": []}, "closed": {"left": [], "right": []}}
        label = {"both": "des deux yeux", "left": "de l'oeil gauche", "right": "de l'oeil droit"}[target]
        print(f"Calibrage {label} : ouvre grand les yeux...")

    while running:
        if camera_enabled:
            ret, frame = cap.read()
        else:
            ret, frame = False, None

        if camera_enabled and not ret:
            continue

        open_l, open_r = smooth_open_l.value, smooth_open_r.value
        gx_l, gx_r = smooth_gx_l.value, smooth_gx_r.value
        gy_l, gy_r = smooth_gy_l.value, smooth_gy_r.value
        brow_h_l, brow_h_r = smooth_brow_h_l.value, smooth_brow_h_r.value
        brow_t_l, brow_t_r = smooth_brow_t_l.value, smooth_brow_t_r.value
        cheek_l, cheek_r = smooth_cheek_l.value, smooth_cheek_r.value

        if camera_enabled:
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            bs = blendshapes_to_dict(result.face_blendshapes)
        else:
            result = None
            bs = {}

        if bs:
            blink_l = bs.get("eyeBlinkLeft", 0.0)
            blink_r = bs.get("eyeBlinkRight", 0.0)
            squint_l = bs.get("eyeSquintLeft", 0.0)
            squint_r = bs.get("eyeSquintRight", 0.0)
            wide_l = bs.get("eyeWideLeft", 0.0)
            wide_r = bs.get("eyeWideRight", 0.0)

            raw_open_l_base = clamp(1.0 - blink_l - 0.4 * squint_l + 0.6 * wide_l, 0.0, 1.6)
            raw_open_r_base = clamp(1.0 - blink_r - 0.4 * squint_r + 0.6 * wide_r, 0.0, 1.6)

            look_in_l = bs.get("eyeLookInLeft", 0.0)
            look_out_l = bs.get("eyeLookOutLeft", 0.0)
            look_in_r = bs.get("eyeLookInRight", 0.0)
            look_out_r = bs.get("eyeLookOutRight", 0.0)
            look_up_l = bs.get("eyeLookUpLeft", 0.0)
            look_down_l = bs.get("eyeLookDownLeft", 0.0)
            look_up_r = bs.get("eyeLookUpRight", 0.0)
            look_down_r = bs.get("eyeLookDownRight", 0.0)

            raw_gx_l = clamp((look_in_l - look_out_l) * GAZE_X_SIGN, -1.0, 1.0)
            raw_gx_r = clamp((look_out_r - look_in_r) * GAZE_X_SIGN, -1.0, 1.0)
            raw_gy_l = clamp((look_down_l - look_up_l) * GAZE_Y_SIGN, -1.0, 1.0)
            raw_gy_r = clamp((look_down_r - look_up_r) * GAZE_Y_SIGN, -1.0, 1.0)

            brow_down_l = bs.get("browDownLeft", 0.0)
            brow_down_r = bs.get("browDownRight", 0.0)
            brow_outer_l = bs.get("browOuterUpLeft", 0.0)
            brow_outer_r = bs.get("browOuterUpRight", 0.0)
            brow_inner = bs.get("browInnerUp", 0.0)

            raw_brow_h_l = clamp(brow_inner + brow_outer_l - brow_down_l, -1.0, 1.0)
            raw_brow_h_r = clamp(brow_inner + brow_outer_r - brow_down_r, -1.0, 1.0)
            raw_brow_t_l = clamp(brow_outer_l - brow_inner, -1.0, 1.0)
            raw_brow_t_r = clamp(brow_outer_r - brow_inner, -1.0, 1.0)

            raw_cheek_l = clamp(bs.get("cheekSquintLeft", 0.0), 0.0, 1.0)
            raw_cheek_r = clamp(bs.get("cheekSquintRight", 0.0), 0.0, 1.0)

            if calib_state == "open":
                if calib_target in ("both", "left"):
                    calib_samples["open"]["left"].append(raw_open_l_base)
                if calib_target in ("both", "right"):
                    calib_samples["open"]["right"].append(raw_open_r_base)
            elif calib_state == "closed":
                if calib_target in ("both", "left"):
                    calib_samples["closed"]["left"].append(raw_open_l_base)
                if calib_target in ("both", "right"):
                    calib_samples["closed"]["right"].append(raw_open_r_base)

            raw_open_l = apply_calibration(raw_open_l_base, calib["left"])
            raw_open_r = apply_calibration(raw_open_r_base, calib["right"])

            open_l = smooth_open_l.update(raw_open_l)
            open_r = smooth_open_r.update(raw_open_r)
            gx_l = smooth_gx_l.update(raw_gx_l)
            gx_r = smooth_gx_r.update(raw_gx_r)
            gy_l = smooth_gy_l.update(raw_gy_l)
            gy_r = smooth_gy_r.update(raw_gy_r)
            brow_h_l = smooth_brow_h_l.update(raw_brow_h_l)
            brow_h_r = smooth_brow_h_r.update(raw_brow_h_r)
            brow_t_l = smooth_brow_t_l.update(raw_brow_t_l)
            brow_t_r = smooth_brow_t_r.update(raw_brow_t_r)
            cheek_l = smooth_cheek_l.update(raw_cheek_l)
            cheek_r = smooth_cheek_r.update(raw_cheek_r)

            open_l = max(0.03, open_l - cheek_l * 0.25)
            open_r = max(0.03, open_r - cheek_r * 0.25)

            if PRINT_DEBUG:
                print(f"[G] open={open_l:.2f} gx={gx_l:.2f} brow={brow_h_l:.2f} cheek={cheek_l:.2f} | "
                      f"[D] open={open_r:.2f} gx={gx_r:.2f} brow={brow_h_r:.2f} cheek={cheek_r:.2f}")

            if debug_window and result is not None and result.face_landmarks:
                info = [
                    f"Oeil G: open={open_l:.2f} gx={gx_l:.2f} gy={gy_l:.2f}",
                    f"Oeil D: open={open_r:.2f} gx={gx_r:.2f} gy={gy_r:.2f}",
                    f"Sourcil G: {brow_h_l:.2f}  Sourcil D: {brow_h_r:.2f}",
                    f"Joue G: {cheek_l:.2f}  Joue D: {cheek_r:.2f}",
                ]
                dbg = draw_debug_overlay(frame, result.face_landmarks[0], w, h, info)
                if calib_state != "normal":
                    remaining = max(0.0, calib_timer_end - time.time())
                    label = "OUVRE grand les yeux" if calib_state == "open" else "FERME les yeux"
                    dbg = draw_calib_banner_cv(dbg, label, remaining)
                cv2.imshow(DEBUG_WIN_NAME, dbg)
                if not debug_positioned:
                    cv2.moveWindow(DEBUG_WIN_NAME, WIN_POS_X + WIN_W + 20, WIN_POS_Y)
                    debug_positioned = True

        elif debug_window:
            if camera_enabled and frame is not None:
                show = frame
            else:
                show = np.full((360, 480, 3), 30, dtype=np.uint8)
                cv2.putText(show, "CAMERA EN PAUSE (touche V)", (20, 180),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.imshow(DEBUG_WIN_NAME, show)
            if not debug_positioned:
                cv2.moveWindow(DEBUG_WIN_NAME, WIN_POS_X + WIN_W + 20, WIN_POS_Y)
                debug_positioned = True

        # --- Transitions du calibrage ---
        if calib_state == "open" and time.time() >= calib_timer_end:
            calib_state = "closed"
            calib_timer_end = time.time() + CALIB_PHASE_SECONDS
            print("Calibrage : ferme les yeux...")
        elif calib_state == "closed" and time.time() >= calib_timer_end:
            sides = ["left", "right"] if calib_target == "both" else [calib_target]
            for side in sides:
                opens = calib_samples["open"][side]
                closeds = calib_samples["closed"][side]
                if len(opens) >= 5 and len(closeds) >= 5:
                    hi = float(np.percentile(opens, 90))
                    lo = float(np.percentile(closeds, 10))
                    if hi - lo > 0.05:
                        calib[side] = {"min": lo, "max": hi}
            save_calibration(calib)
            print("Calibrage termine :", calib)
            calib_state = "normal"

        # --- Rendu Pygame ---
        screen.fill(BG_COLOR)
        eye_w = 220
        cx_left, cx_right = WIN_W // 2 - 160, WIN_W // 2 + 160
        cy = WIN_H // 2 + 20

        draw_eye(screen, skeleton, image_mode_enabled, cx_left, cy, eye_w, open_r, gx_r, gy_r, mirror=1)
        draw_eye(screen, skeleton, image_mode_enabled, cx_right, cy, eye_w, open_l, gx_l, gy_l, mirror=-1)

        draw_eyebrow(screen, cx_left, cy, eye_w, brow_h_r, brow_t_r, mirror=1)
        draw_eyebrow(screen, cx_right, cy, eye_w, brow_h_l, brow_t_l, mirror=-1)

        if calib_state != "normal":
            remaining = max(0.0, calib_timer_end - time.time())
            label = "OUVRE grand les yeux" if calib_state == "open" else "FERME les yeux"
            draw_calib_banner_pygame(screen, font, label, remaining)

        status = f"Camera: {'ON' if camera_enabled else 'PAUSE'} (V)   Image: {'ON' if image_mode_enabled else 'OFF'} (I)   Squelette: {'oui' if skeleton else 'non defini (K)'}"
        status_surf = small_font.render(status, True, (150, 150, 150))
        screen.blit(status_surf, (10, WIN_H - 22))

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
                        cv2.destroyWindow(DEBUG_WIN_NAME)
                        debug_positioned = False
                elif event.key == pygame.K_p:
                    PRINT_DEBUG = not PRINT_DEBUG
                    print("Debug console:", "ON" if PRINT_DEBUG else "OFF")
                elif event.key == pygame.K_v:
                    camera_enabled = not camera_enabled
                    print("Camera :", "activee" if camera_enabled else "en pause")
                elif event.key == pygame.K_i:
                    if skeleton is None:
                        print("Aucun squelette d'image defini. Appuie sur K pour en creer un.")
                    else:
                        image_mode_enabled = not image_mode_enabled
                        print("Mode image :", "active" if image_mode_enabled else "desactive")
                elif event.key == pygame.K_c and calib_state == "normal" and camera_enabled:
                    start_calibration("both")
                elif event.key == pygame.K_1 and calib_state == "normal" and camera_enabled:
                    start_calibration("left")
                elif event.key == pygame.K_2 and calib_state == "normal" and camera_enabled:
                    start_calibration("right")
                elif event.key == pygame.K_k:
                    if not camera_enabled:
                        print("Active la camera (V) avant de definir un squelette.")
                    else:
                        ok = run_define_skeleton(cap, landmarker, start_time)
                        if ok:
                            skeleton = load_skeleton()
                            image_mode_enabled = True
                        if not debug_window:
                            pass
                        debug_positioned = False

        if cv2.waitKey(1) & 0xFF == ord('q'):
            running = False

    landmarker.close()
    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()


if __name__ == "__main__":
    main()
