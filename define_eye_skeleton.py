"""
Outil de calibration : definit le "squelette" (4 points cles) sur une image
que tu fournis, pour que spidey_eyes.py deforme CETTE image au lieu de
dessiner une forme vectorielle.

Usage :
    python define_eye_skeleton.py chemin/vers/ton_oeil.png

Clique dans cet ordre exact (4 clics) :
    1) Coin GAUCHE de la forme (pointe la plus a gauche)
    2) Sommet du HAUT (le point le plus haut de la paupiere superieure)
    3) Coin DROIT de la forme (pointe la plus a droite)
    4) Point du BAS (le point le plus bas de la paupiere inferieure)

Touches :
    clic gauche -> place le point suivant
    r           -> recommencer
    s           -> sauvegarder (une fois les 4 points places) -> eye_skeleton.json
    q / ESC     -> quitter sans sauvegarder

Conseil : utilise une image avec fond TRANSPARENT (PNG avec canal alpha),
sinon le fond de l'image sera visible comme un rectangle derriere l'oeil.
"""

import sys
import os
import json
import cv2
import numpy as np

LABELS = ["gauche", "haut", "droit", "bas"]
COLORS = [(0, 255, 0), (0, 200, 255), (0, 0, 255), (255, 0, 255)]


def main():
    if len(sys.argv) < 2:
        print("Usage: python define_eye_skeleton.py chemin/vers/image.png")
        sys.exit(1)

    img_path = os.path.abspath(sys.argv[1])
    if not os.path.exists(img_path):
        print("Fichier introuvable :", img_path)
        sys.exit(1)

    base_img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if base_img is None:
        print("Impossible de lire l'image :", img_path)
        sys.exit(1)

    if base_img.shape[2] == 3:
        base_img = cv2.cvtColor(base_img, cv2.COLOR_BGR2BGRA)

    h, w = base_img.shape[:2]
    points = []

    def render():
        # composite sur fond gris pour bien voir les zones transparentes
        bg = np.full((h, w, 3), 60, dtype=np.uint8)
        alpha = base_img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = base_img[:, :, :3].astype(np.float32)
        composited = (rgb * alpha + bg.astype(np.float32) * (1 - alpha)).astype(np.uint8)
        disp = composited.copy()
        for i, p in enumerate(points):
            cv2.circle(disp, p, 6, COLORS[i], -1)
            cv2.putText(disp, f"{i+1}:{LABELS[i]}", (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[i], 2)
        next_label = LABELS[len(points)] if len(points) < 4 else "termine - appuie sur S"
        cv2.putText(disp, f"Clique: {next_label}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Definir le squelette", disp)

    def on_click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
            render()

    cv2.namedWindow("Definir le squelette")
    cv2.setMouseCallback("Definir le squelette", on_click)
    render()

    while True:
        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord('q')):
            print("Annule, rien n'a ete sauvegarde.")
            break
        elif key == ord('r'):
            points.clear()
            render()
        elif key == ord('s'):
            if len(points) < 4:
                print("Il faut placer les 4 points avant de sauvegarder.")
                continue
            out_dir = os.path.dirname(os.path.abspath(__file__))
            json_path = os.path.join(out_dir, "eye_skeleton.json")
            cfg = {
                "image_path": img_path,
                "points": {
                    "left": list(points[0]),
                    "top": list(points[1]),
                    "right": list(points[2]),
                    "bottom": list(points[3]),
                },
            }
            with open(json_path, "w") as f:
                json.dump(cfg, f, indent=2)
            print("Squelette sauvegarde ->", json_path)
            print("Relance spidey_eyes.py : il utilisera automatiquement cette image.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
