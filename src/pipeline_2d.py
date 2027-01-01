import os
import re
import glob
import hashlib
import math
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
try:
    from gemini_cryo_advisor_multi_llm import gemini_locate_iceball_prior, gemini_review_dosimetry
except ImportError:
    from gemini_cryo_advisor import gemini_locate_iceball_prior, gemini_review_dosimetry
from corrections import apply_corrections

# --- 1. LIR + CUMULATIVE COLD DOSIMETRY (CCD) MODEL (Cornelis et al., 2025 & 2026) ---
def compute_lir_and_ccd(filename, def_sys="A", def_cfg="single", def_pwr=100.0, def_cyc=2, def_thaw="passive", def_min=5.0):
    fn = filename.upper()
    sys_type = "C" if any(k in fn for k in ["SYSC", "NITROGEN", "ICECURE"]) else (
               "B" if any(k in fn for k in ["SYSB", "ENDOCARE", "VARIAN"]) else (
               "A" if any(k in fn for k in ["SYSA", "BOSTON"]) else def_sys))

    cfg = "cluster" if ("CLUSTER" in fn or "MULTI" in fn or def_cfg == "cluster") else "single"
    thaw = "active" if ("ACTIVE" in fn or def_thaw.lower() == "active") else "passive"

    m_pwr = re.search(r"(\d+)\s*(?:PCT|%)", fn)
    power_pct = float(m_pwr.group(1)) if m_pwr else float(def_pwr)
    power_frac = np.clip(power_pct / 100.0, 0.2, 1.0)

    m_cyc = re.search(r"(\d+)\s*(?:CYC|CYCLES?)", fn)
    cycles = int(m_cyc.group(1)) if m_cyc else int(def_cyc)

    m_min = re.search(r"(\d+(?:\.\d+)?)\s*MIN", fn)
    freeze_min = float(m_min.group(1)) if m_min else float(def_min)
    t_per_cycle_sec = freeze_min * 60.0

    if sys_type == "C":
        lir20_full, lir40_full = 0.806, 0.603
    elif sys_type == "B":
        lir20_full, lir40_full = 0.696, 0.514
    else:
        lir20_full, lir40_full = (0.793, 0.609) if cfg == "cluster" else (0.696, 0.440)

    lir20_eff = lir20_full * power_frac
    lir40_eff = lir40_full * power_frac

    if thaw == "passive":
        amp_mult = 1.0 if cycles <= 1 else (2.41 if cycles == 2 else 3.82)
    else:
        amp_mult = float(cycles)

    cf = 1.0 / power_frac
    t_eff_ccd = (t_per_cycle_sec / cf) * amp_mult
    cell_death_prob = 1.0 / (1.0 + math.exp(-0.0538 * (t_eff_ccd - 86.0)))
    tier = "T1 (Validated)" if t_per_cycle_sec <= 180 else ("T2 (Extrapolated)" if t_per_cycle_sec <= 360 else "T3 (Unvalidated)")
    sigma_px = float(np.clip(28.0 + (freeze_min * 2.2) + (12.0 if cfg == "cluster" else 0.0), 30.0, 75.0))

    return {
        "sys": sys_type, "cfg": cfg, "power_pct": int(power_pct), "cycles": cycles,
        "thaw": thaw, "freeze_min": freeze_min, "lir20": lir20_eff, "lir40": lir40_eff,
        "ccd_sec": t_eff_ccd, "kill_prob": cell_death_prob, "tier": tier, "sigma_px": sigma_px
    }

# --- 2. TRANSFER LEARNING U-NET (Encodeur ResNet18 pré-entraîné pour petits datasets) ---
class PretrainedIceballUNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.enc1 = nn.Sequential(base.conv1, base.bn1, base.relu) # 64, H/2
        self.pool = base.maxpool
        self.enc2 = base.layer1 # 64, H/4
        self.enc3 = base.layer2 # 128, H/8
        self.enc4 = base.layer3 # 256, H/16

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.up1 = nn.ConvTranspose2d(64, 64, 2, stride=2)
        self.dec1 = nn.Sequential(nn.Conv2d(128, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.final = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        # x est (B, 3, 256, 256)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        out = F.interpolate(d1, size=x.shape[2:], mode="bilinear", align_corners=False)
        return torch.sigmoid(self.final(out))

# --- 3. PRÉTRAITEMENT COHÉRENT (MÊMES 3 CANAUX EN ENTRAÎNEMENT ET EN PRÉDICTION) ---
def crop_white_borders(gray_img):
    non_white = np.where(gray_img < 245)
    if len(non_white[0]) == 0 or len(non_white[1]) == 0:
        return gray_img, (0, gray_img.shape[0], 0, gray_img.shape[1])
    y1, y2 = non_white[0].min(), non_white[0].max() + 1
    x1, x2 = non_white[1].min(), non_white[1].max() + 1
    return gray_img[y1:y2, x1:x2], (y1, y2, x1, x2)

def build_3ch_input(gray_crop, size=256):
    """
    Construit 3 canaux strictement identiques entre train et test :
    [0] Image CBCT brute normalisée
    [1] Image CBCT rehaussée par CLAHE (frontière thermique)
    [2] Image lissée par filtre bilatéral (supprime le bruit speckle CBCT tout en gardant le bord)
    """
    resized_u8 = cv2.resize(gray_crop, (size, size))
    raw_f = resized_u8.astype(np.float32) / 255.0
    clahe_f = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(resized_u8).astype(np.float32) / 255.0
    bilateral_f = cv2.bilateralFilter(resized_u8, 9, 50, 50).astype(np.float32) / 255.0
    return np.stack([raw_f, clahe_f, bilateral_f], axis=0), resized_u8

def format_mask(mask_gray):
    if np.mean(mask_gray > 127) > 0.5:
        return (mask_gray < 127).astype(np.float32)
    return (mask_gray > 127).astype(np.float32)

class CBCTSliceDataset(Dataset):
    def __init__(self, img_paths, mask_paths, size=256, augment=True, repeats=12):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.size = size
        self.augment = augment
        self.repeats = repeats if augment else 1

    def __len__(self):
        return len(self.img_paths) * self.repeats

    def __getitem__(self, idx):
        real_idx = idx % len(self.img_paths)
        img = cv2.imread(self.img_paths[real_idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(self.mask_paths[real_idx], cv2.IMREAD_GRAYSCALE)

        full_shape = img.shape[:2]
        img, (y1, y2, x1, x2) = crop_white_borders(img)
        if mask.shape[:2] == full_shape:  # masque dessiné sur l'image complète : même recadrage que l'image
            mask = mask[y1:y2, x1:x2]
        inp_3ch, _ = build_3ch_input(img, self.size)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask = format_mask(mask)

        if self.augment:
            if random.random() > 0.5:
                inp_3ch = np.flip(inp_3ch, axis=2).copy()
                mask = np.fliplr(mask).copy()
            angle = random.uniform(-12, 12)
            scale = random.uniform(0.92, 1.08)
            M = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), angle, scale)
            for c in range(3):
                inp_3ch[c] = cv2.warpAffine(inp_3ch[c], M, (self.size, self.size), borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (self.size, self.size), flags=cv2.INTER_NEAREST, borderValue=0)

        return (
            torch.tensor(inp_3ch, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        )

def dice_bce_loss(pred, target):
    bce = nn.BCELoss()(pred, target)
    smooth = 1e-5
    intersection = (pred * target).sum()
    dice = 1.0 - (2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return 0.5 * (bce + dice)

def refine_iceball_with_grabcut(gray_256, init_mask_256):
    """
    Raffine le contour initial (U-Net + Gemini) avec OpenCV GrabCut sur l'image CBCT
    débruitée afin d'épouser exactement la frontière hypoatténuante de la boule de glace.
    """
    if np.sum(init_mask_256 > 127) < 25:
        return init_mask_256
    try:
        denoised = cv2.bilateralFilter(gray_256, 9, 50, 50)
        bgr = cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
        gc_mask = np.full((256, 256), cv2.GC_BGD, dtype=np.uint8)

        dilated = cv2.dilate(init_mask_256, np.ones((15, 15), np.uint8))
        eroded = cv2.erode(init_mask_256, np.ones((7, 7), np.uint8))

        gc_mask[dilated > 127] = cv2.GC_PR_BGD
        gc_mask[init_mask_256 > 127] = cv2.GC_PR_FGD
        if np.sum(eroded > 127) > 15:
            gc_mask[eroded > 127] = cv2.GC_FGD

        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        cv2.grabCut(bgr, gc_mask, None, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_MASK)
        refined = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return refined if np.sum(refined > 127) > 25 else init_mask_256
    except Exception:
        return init_mask_256

def compute_isotherm_masks(mask_0c_uint8, lir20, lir40):
    bin_0c = (mask_0c_uint8 > 127).astype(np.uint8)
    if np.sum(bin_0c) == 0:
        return np.zeros_like(mask_0c_uint8), np.zeros_like(mask_0c_uint8)
    dist_inside = cv2.distanceTransform(bin_0c, cv2.DIST_L2, 5)
    max_r = float(dist_inside.max())
    if max_r <= 2.0:
        return np.zeros_like(mask_0c_uint8), np.zeros_like(mask_0c_uint8)
    mask_20c = ((dist_inside >= (1.0 - lir20) * max_r).astype(np.uint8)) * 255
    mask_40c = ((dist_inside >= (1.0 - lir40) * max_r).astype(np.uint8)) * 255
    return mask_20c, mask_40c

def valid_images(folder):
    exts = (".png", ".jpg", ".jpeg")
    return sorted([f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(exts)])

def dataset_signature(img_paths, mask_paths):
    """Empreinte du contenu des images et masques : change dès qu'un masque est corrigé."""
    h = hashlib.md5()
    for p in sorted(list(img_paths) + list(mask_paths)):
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("predictions", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PretrainedIceballUNet().to(device)
    weights_path = "models/iceball_resnet18.pth"
    count_path = "models/train_signature.txt"

    def_sys = os.environ.get("CRYO_SYSTEM", "A")
    def_cfg = os.environ.get("NEEDLE_CONFIG", "single")
    def_pwr = float(os.environ.get("POWER_PERCENT", "100"))
    def_cyc = int(os.environ.get("NUM_CYCLES", "2"))
    def_thaw = os.environ.get("THAW_TYPE", "passive")
    def_min = float(os.environ.get("FREEZE_MINUTES", "5"))

    # Corrections manuelles (traits rouges dans data/corrections) -> masques d'entraînement
    n_corr = apply_corrections()
    if n_corr:
        print(f"[CORRECTIONS] {n_corr} masque(s) corrigé(s) à partir de data/corrections")

    # Appariement par nom de fichier (insensible à la casse et à .jpg/.png)
    raw_imgs = valid_images("data/train/images")
    raw_masks = valid_images("data/train/masks")
    mask_map = {os.path.splitext(os.path.basename(m))[0].lower(): m for m in raw_masks}

    train_imgs, train_masks = [], []
    for img_p in raw_imgs:
        stem = os.path.splitext(os.path.basename(img_p))[0].lower()
        if stem in mask_map:
            train_imgs.append(img_p)
            train_masks.append(mask_map[stem])

    print(f"[DATASET] {len(train_imgs)} paires valides trouvées.")

    signature = dataset_signature(train_imgs, train_masks)
    prev_sig = open(count_path).read().strip() if os.path.exists(count_path) else ""
    need_retrain = len(train_imgs) > 0 and (not os.path.exists(weights_path) or signature != prev_sig)

    if need_retrain:
        print(f"Fine-tuning ResNet18 U-Net on {len(train_imgs)} CBCT slices...")
        dataset = CBCTSliceDataset(train_imgs, train_masks, augment=True, repeats=12)
        loader = DataLoader(dataset, batch_size=min(4, len(dataset)), shuffle=True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

        model.train()
        for epoch in range(25):
            ep_loss = 0.0
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = dice_bce_loss(model(x), y)
                loss.backward()
                optimizer.step()
                ep_loss += loss.item()
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/25 - Loss: {ep_loss/len(loader):.4f}")

        torch.save(model.state_dict(), weights_path)
        with open(count_path, "w") as f:
            f.write(signature)
        print("Training finished and weights saved.")
    elif os.path.exists(weights_path):
        print("Loading saved ResNet18 U-Net weights...")
        model.load_state_dict(torch.load(weights_path, map_location=device))

    inbox_files = [f for f in valid_images("data/inbox") if not os.path.basename(f).startswith("done_")]
    if inbox_files:
        model.eval()
        for fpath in inbox_files:
            fname = os.path.basename(fpath)
            dos = compute_lir_and_ccd(fname, def_sys, def_cfg, def_pwr, def_cyc, def_thaw, def_min)

            orig = cv2.imread(fpath)
            gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
            cropped_gray, (y1, y2, x1, x2) = crop_white_borders(gray)
            ch, cw = cropped_gray.shape[:2]

            inp_3ch, resized_u8 = build_3ch_input(cropped_gray, 256)
            gemini_att, gemini_seed = gemini_locate_iceball_prior(resized_u8)

            unet_prob = np.zeros((256, 256), dtype=np.float32)
            if os.path.exists(weights_path):
                with torch.no_grad():
                    unet_prob = model(torch.tensor(inp_3ch).unsqueeze(0).to(device)).squeeze().cpu().numpy()

            # Fusion intelligente : U-Net pré-entraîné + localisation Gemini + GrabCut
            if gemini_att is not None:
                roi_mask = (gemini_att > 0.25).astype(np.float32)
                unet_in_roi = (unet_prob * roi_mask > 0.45).astype(np.uint8) * 255
                # U-Net dans la ROI Gemini si assez de pixels ; sinon contour polygonal Gemini ;
                # sinon (boîte seule) U-Net standard
                if np.sum(unet_in_roi > 127) > 40:
                    seed_mask = unet_in_roi
                elif gemini_seed is not None:
                    seed_mask = gemini_seed
                else:
                    seed_mask = (unet_prob > 0.5).astype(np.uint8) * 255
            else:
                seed_mask = (unet_prob > 0.5).astype(np.uint8) * 255

            clean_256 = refine_iceball_with_grabcut(resized_u8, seed_mask)

            pred_crop_0c = cv2.resize(clean_256, (cw, ch), interpolation=cv2.INTER_NEAREST)
            full_0c = np.zeros(gray.shape[:2], dtype=np.uint8)
            full_0c[y1:y2, x1:x2] = pred_crop_0c
            full_20c, full_40c = compute_isotherm_masks(full_0c, dos["lir20"], dos["lir40"])

            overlay = orig.copy()
            c_0c, _ = cv2.findContours(full_0c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c_20c, _ = cv2.findContours(full_20c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c_40c, _ = cv2.findContours(full_40c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            cv2.drawContours(overlay, c_0c, -1, (0, 0, 255), 2)
            cv2.drawContours(overlay, c_20c, -1, (0, 255, 255), 2)
            cv2.drawContours(overlay, c_40c, -1, (255, 255, 0), 2)

            status = "ADEQUATE (>=80%)" if dos["kill_prob"] >= 0.80 else "ESCALATE (<80%)"
            cv2.putText(overlay, f"Sys {dos['sys']} ({dos['cfg']}) | {dos['power_pct']}% Pwr | {dos['cycles']}x{int(dos['freeze_min'])}m ({dos['thaw']})", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            cv2.putText(overlay, f"0C (Red) | -20C LIR:{int(dos['lir20']*100)}% (Yel) | -40C LIR:{int(dos['lir40']*100)}% (Cyn)", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
            cv2.putText(overlay, f"CCD: {int(dos['ccd_sec'])}s | Marginal Kill: {dos['kill_prob']*100:.1f}% [{status}] {dos['tier']}", (8, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 0) if dos["kill_prob"] >= 0.80 else (0, 140, 255), 1)

            cv2.imwrite(f"predictions/margin_{fname}", overlay)
            cv2.imwrite(f"predictions/mask_{fname}", full_0c)
            os.rename(fpath, os.path.join("data/inbox", f"done_{fname}"))

            print(f"Processed {fname} -> CCD={int(dos['ccd_sec'])}s, Kill={dos['kill_prob']*100:.1f}% ({status})")
            stem = os.path.splitext(fname)[0]
            gemini_review_dosimetry(f"predictions/margin_{fname}", dos, f"predictions/report_{stem}.txt")

if __name__ == "__main__":
    main()
