"""
Corrections manuelles : convertit des annotations au trait rouge en masques d'entraînement.

Utilisation : copier l'image ORIGINALE (pas l'overlay predictions/margin_*), tracer au trait rouge épais le
contour de la boule de glace (ou la remplir), puis la déposer dans data/corrections/ avec le même nom que
l'image d'origine (suffixes acceptés : _corr, _annot, _correction, _corrige).
"""
import os
import glob
import shutil
import cv2
import numpy as np

EXTS = (".png", ".jpg", ".jpeg")
SUFFIXES = ("_correction", "_corrige", "_annot", "_corr")


def _list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(EXTS))


def _key(path):
    """Clé d'appariement : nom sans extension, minuscule, sans préfixe done_ ni suffixe _corr/_annot."""
    s = os.path.splitext(os.path.basename(path))[0].lower()
    if s.startswith("done_"):
        s = s[5:]
    for suf in SUFFIXES:
        if s.endswith(suf):
            s = s[: -len(suf)]
            break
    return s


def red_stroke_mask(annot_bgr):
    """Pixels rouges vifs (tolérant à l'anti-aliasing et à la compression JPEG)."""
    b = annot_bgr[..., 0].astype(np.int16)
    g = annot_bgr[..., 1].astype(np.int16)
    r = annot_bgr[..., 2].astype(np.int16)
    return ((r > 150) & (r - g > 80) & (r - b > 80)).astype(np.uint8) * 255


def _enclosed(mask):
    """Pixels de fond entièrement entourés par le trait (non atteignables depuis le bord)."""
    h, w = mask.shape
    pad = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(pad, flood_mask, (0, 0), 255)
    return ((pad[1:-1, 1:-1] == 0).astype(np.uint8)) * 255


def stroke_to_region(stroke):
    """
    Transforme le trait rouge en région pleine.
    Retourne (masque 0/255, mode) avec mode in {"outline", "filled", "hull"}, ou (None, None).
      outline : contour fermé (même avec de petits trous dans le trait) -> intérieur rempli
      filled  : zone peinte au pinceau plein
      hull    : trait ouvert impossible à fermer -> enveloppe convexe (à vérifier)
    """
    stroke = (stroke > 0).astype(np.uint8) * 255
    if np.count_nonzero(stroke) < 20:
        return None, None
    stroke = cv2.morphologyEx(stroke, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    # On dilate le trait de plus en plus fort jusqu'à obtenir un contour fermé (comble les trous du trait),
    # on remplit l'intérieur, puis on ré-érode pour retrouver la taille d'origine.
    for r in (0, 3, 7, 12):
        if r == 0:
            dil, ker = stroke, None
        else:
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            dil = cv2.dilate(stroke, ker)
        holes = _enclosed(dil)
        if np.count_nonzero(holes) >= 30:
            region = cv2.bitwise_or(dil, holes)
            if ker is not None:
                region = cv2.erode(region, ker)
            # Le centre du trait = la frontière : on retire la moitié extérieure du trait
            dist = cv2.distanceTransform(stroke, cv2.DIST_L2, 3)
            hw = int(np.clip(round(float(np.percentile(dist[stroke > 0], 95))), 0, 6))
            if hw >= 1:
                eroded = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hw + 1, 2 * hw + 1)))
                if np.count_nonzero(eroded) >= 30:
                    region = eroded
            return region, "outline"

    # Pas de contour fermé : zone peinte pleine ou trait ouvert
    hull = cv2.convexHull(cv2.findNonZero(stroke))
    hull_mask = np.zeros_like(stroke)
    cv2.fillConvexPoly(hull_mask, hull, 255)
    solidity = np.count_nonzero(stroke) / max(np.count_nonzero(hull_mask), 1)
    if solidity > 0.6:
        filled = cv2.morphologyEx(stroke, cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        return filled, "filled"
    return hull_mask, "hull"


def apply_corrections(corr_dir="data/corrections", train_img_dir="data/train/images",
                      train_mask_dir="data/train/masks", inbox_dir="data/inbox",
                      preview_dir="predictions"):
    """
    Pour chaque image annotée de corr_dir : retrouve l'image d'origine (train, sinon inbox),
    génère le masque, l'écrit dans train_mask_dir (remplace l'ancien, sauvegardé dans masks_old)
    et écrit un contrôle visuel predictions/correction_check_<nom>.png.
    Retourne le nombre de corrections appliquées.
    """
    corr_files = _list_images(corr_dir)
    if not corr_files:
        return 0
    os.makedirs(train_img_dir, exist_ok=True)
    os.makedirs(train_mask_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    train_idx = {_key(p): p for p in _list_images(train_img_dir)}
    inbox_idx = {_key(p): p for p in _list_images(inbox_dir)}

    applied = 0
    for cpath in corr_files:
        cname = os.path.basename(cpath)
        key = _key(cpath)
        src = train_idx.get(key)
        if src is None and key in inbox_idx:
            name = os.path.basename(inbox_idx[key])
            if name.lower().startswith("done_"):
                name = name[5:]
            src = os.path.join(train_img_dir, name)
            shutil.copy2(inbox_idx[key], src)
            train_idx[key] = src
            print(f"[CORRECTION] {cname}: image ajoutée au jeu d'entraînement depuis data/inbox ({name})")
        if src is None:
            print(f"[CORRECTION] {cname}: image d'origine introuvable dans data/train/images ni data/inbox -> ignorée")
            continue

        orig = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
        annot = cv2.imread(cpath, cv2.IMREAD_COLOR)
        if orig is None or annot is None:
            print(f"[CORRECTION] {cname}: lecture impossible -> ignorée")
            continue

        if annot.shape[:2] != orig.shape[:2]:
            ar_o = orig.shape[1] / orig.shape[0]
            ar_a = annot.shape[1] / annot.shape[0]
            warn = " ATTENTION proportions différentes, vérifier l'alignement" if abs(ar_o - ar_a) / ar_o > 0.02 else ""
            print(f"[CORRECTION] {cname}: taille {annot.shape[1]}x{annot.shape[0]} != image {orig.shape[1]}x{orig.shape[0]}, redimensionnée.{warn}")
            annot = cv2.resize(annot, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_NEAREST)

        region, mode = stroke_to_region(red_stroke_mask(annot))
        if region is None:
            print(f"[CORRECTION] {cname}: aucun trait rouge détecté -> ignorée")
            continue

        stem = os.path.splitext(os.path.basename(src))[0]
        out_path = os.path.join(train_mask_dir, stem + ".png")
        backup_dir = train_mask_dir.rstrip("/\\") + "_old"
        for old in _list_images(train_mask_dir):
            if os.path.splitext(os.path.basename(old))[0].lower() == stem.lower():
                os.makedirs(backup_dir, exist_ok=True)
                bpath = os.path.join(backup_dir, os.path.basename(old))
                if not os.path.exists(bpath):
                    shutil.copy2(old, bpath)
                if os.path.abspath(old) != os.path.abspath(out_path):
                    os.remove(old)
        cv2.imwrite(out_path, region)

        overlay = cv2.cvtColor(orig, cv2.COLOR_GRAY2BGR)
        cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, (0, 255, 0), 1)
        cv2.putText(overlay, f"correction ({mode})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        cv2.imwrite(os.path.join(preview_dir, f"correction_check_{stem}.png"), overlay)

        print(f"[CORRECTION] {cname} -> masks/{stem}.png ({mode}, {int(np.count_nonzero(region))} px)")
        if mode == "hull":
            print(f"[CORRECTION]   ATTENTION {cname}: contour non fermé, enveloppe convexe utilisée. Fermez le trait pour un résultat exact.")
        applied += 1
    return applied
