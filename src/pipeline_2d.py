import os
import re
import glob
import math
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from gemini_cryo_advisor import gemini_locate_iceball_prior, gemini_review_dosimetry


# --- 1. LIR + CUMULATIVE COLD DOSIMETRY (CCD) MODEL (Cornelis et al., 2025 & 2026) ---
def compute_lir_and_ccd(filename, def_sys="A", def_cfg="single", def_pwr=100.0, def_cyc=2, def_thaw="passive", def_min=5.0):
    """
    Calcule les isothermes contractés par la puissance (LIR * P), la dose froide cumulée
    effective (CCD avec amplification inter-cycles gamma=1.41), la probabilité de mort
    cellulaire en zone marginale (modèle logistique de Vrabel/Cornelis) et le Tier.
    """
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

    # Ratios LIR à 100% de puissance (Cornelis et al., 2025)
    if sys_type == "C":
        lir20_full, lir40_full = 0.806, 0.603
    elif sys_type == "B":
        lir20_full, lir40_full = 0.696, 0.514
    else:
        lir20_full, lir40_full = (0.793, 0.609) if cfg == "cluster" else (0.696, 0.440)

    # Contraction linéaire des isothermes internes sous réduction de puissance (Cornelis et al., 2026, Fig. 2)
    lir20_eff = lir20_full * power_frac
    lir40_eff = lir40_full * power_frac

    # Amplification inter-cycles (gamma = 1.41 en décongélation passive >= 5 min ; 1.0 en active)
    if thaw == "passive":
        amp_mult = 1.0 if cycles <= 1 else (2.41 if cycles == 2 else 3.82)
    else:
        amp_mult = float(cycles)

    # Compensation de puissance (CF = 1 / P) pour le temps de résidence effectif en zone marginale
    cf = 1.0 / power_frac
    t_eff_ccd = (t_per_cycle_sec / cf) * amp_mult

    # Courbe logistique Durée-Létalité : f(t) = 1 / [1 + exp(-0.0538 * (t_eff - 86))]
    cell_death_prob = 1.0 / (1.0 + math.exp(-0.0538 * (t_eff_ccd - 86.0)))

    # Tiers de fiabilité empirique (Table 2)
    if t_per_cycle_sec <= 180:
        tier = "T1 (Validated)"
    elif t_per_cycle_sec <= 360:
        tier = "T2 (Extrapolated)"
    else:
        tier = "T3 (Unvalidated)"

    sigma_px = float(np.clip(28.0 + (freeze_min * 2.2) + (12.0 if cfg == "cluster" else 0.0), 30.0, 75.0))
    return {
        "sys": sys_type, "cfg": cfg, "power_pct": int(power_pct), "cycles": cycles,
        "thaw": thaw, "freeze_min": freeze_min, "lir20": lir20_eff, "lir40": lir40_eff,
        "ccd_sec": t_eff_ccd, "kill_prob": cell_death_prob, "tier": tier, "sigma_px": sigma_px
    }

# --- 2. 2D U-NET ARCHITECTURE (2 Canaux : Image CBCT + Carte de proximité sonde) ---
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class IceballUNet2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.d1 = DoubleConv(2, 32)
        self.d2 = DoubleConv(32, 64)
        self.d3 = DoubleConv(64, 128)
        self.bottleneck = DoubleConv(128, 256)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.u3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.u2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.u1 = DoubleConv(64, 32)
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        c1 = self.d1(x)
        c2 = self.d2(self.pool(c1))
        c3 = self.d3(self.pool(c2))
        b = self.bottleneck(self.pool(c3))
        x = self.u3(torch.cat([self.up3(b), c3], dim=1))
        x = self.u2(torch.cat([self.up2(x), c2], dim=1))
        x = self.u1(torch.cat([self.up1(x), c1], dim=1))
        return torch.sigmoid(self.out(x))

# --- 3. DÉTECTION DU TRAJET DE SONDE (TRÈS BLANC OU TRÈS NOIR) ---
def crop_white_borders(gray_img):
    non_white = np.where(gray_img < 245)
    if len(non_white[0]) == 0 or len(non_white[1]) == 0:
        return gray_img, (0, gray_img.shape[0], 0, gray_img.shape[1])
    y1, y2 = non_white[0].min(), non_white[0].max() + 1
    x1, x2 = non_white[1].min(), non_white[1].max() + 1
    return gray_img[y1:y2, x1:x2], (y1, y2, x1, x2)

def compute_probe_attention_map(gray_256, sigma_px=45.0):
    h, w = gray_256.shape
    yy, xx = np.ogrid[:h, :w]
    center_mask = ((xx - w / 2) ** 2 + (yy - h / 2) ** 2) <= (0.42 * min(h, w)) ** 2

    bright_needle = (gray_256 > 235) & center_mask
    dark_track = (gray_256 < 20) & center_mask

    probe_candidates = (bright_needle | dark_track).astype(np.uint8)
    probe_candidates = cv2.morphologyEx(probe_candidates, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    if np.sum(probe_candidates) > 5:
        inv_mask = 1 - probe_candidates
        dist = cv2.distanceTransform(inv_mask, cv2.DIST_L2, 5)
        att_map = np.exp(-(dist ** 2) / (2 * (sigma_px ** 2)))
    else:
        dist_center = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
        att_map = np.exp(-(dist_center ** 2) / (2 * ((sigma_px * 1.4) ** 2)))

    return att_map.astype(np.float32)

def prepare_2ch_input(gray_crop, size=256, sigma_px=45.0):
    resized_u8 = cv2.resize(gray_crop, (size, size))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized_u8).astype(np.float32) / 255.0
    probe_map = compute_probe_attention_map(resized_u8, sigma_px=sigma_px)
    return np.stack([enhanced, probe_map], axis=0)

def format_mask(mask_gray):
    if np.mean(mask_gray > 127) > 0.5:
        return (mask_gray < 127).astype(np.float32)
    return (mask_gray > 127).astype(np.float32)

# --- 4. DATASET & AUGMENTATION ANATOMIQUE ---
class CBCTSliceDataset(Dataset):
    def __init__(self, img_paths, mask_paths, size=256, augment=True, repeats=25):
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

        img, _ = crop_white_borders(img)
        inp_2ch = prepare_2ch_input(img, self.size, sigma_px=48.0)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask = format_mask(mask)

        if self.augment:
            angle = random.uniform(-15, 15)
            scale = random.uniform(0.9, 1.1)
            M = cv2.getRotationMatrix2D((self.size / 2, self.size / 2), angle, scale)
            inp_2ch[0] = cv2.warpAffine(inp_2ch[0], M, (self.size, self.size), borderMode=cv2.BORDER_REFLECT)
            inp_2ch[1] = cv2.warpAffine(inp_2ch[1], M, (self.size, self.size), borderMode=cv2.BORDER_REFLECT)
            mask = cv2.warpAffine(mask, M, (self.size, self.size), flags=cv2.INTER_NEAREST, borderValue=0)

            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-0.08, 0.08)
            inp_2ch[0] = np.clip(inp_2ch[0] * alpha + beta, 0.0, 1.0)

        return (
            torch.tensor(inp_2ch, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        )

def dice_bce_loss(pred, target):
    bce = nn.BCELoss()(pred, target)
    smooth = 1e-5
    intersection = (pred * target).sum()
    dice = 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return 0.5 * (bce + dice)

# --- 5. EXTRACTION DES ISOTHERMES CONTRACTÉS & DOSIMÉTRIE CCD ---
def filter_best_iceball_region(prob_map, probe_att_map):
    weighted_prob = prob_map * (0.4 + 0.6 * probe_att_map)
    bin_mask = (weighted_prob > 0.35).astype(np.uint8)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask)

    if num_labels <= 1:
        return (bin_mask * 255).astype(np.uint8)

    best_label = 1
    best_score = -1.0
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < 30:
            continue
        region_mask = (labels == lbl)
        score = float(np.sum(probe_att_map[region_mask] * prob_map[region_mask]))
        if score > best_score:
            best_score = score
            best_label = lbl

    return ((labels == best_label).astype(np.uint8)) * 255

def compute_isotherm_masks(mask_0c_uint8, lir20, lir40):
    bin_0c = (mask_0c_uint8 > 127).astype(np.uint8)
    if np.sum(bin_0c) == 0:
        return np.zeros_like(mask_0c_uint8), np.zeros_like(mask_0c_uint8)

    dist_inside = cv2.distanceTransform(bin_0c, cv2.DIST_L2, 5)
    max_r = float(dist_inside.max())
    if max_r <= 2.0:
        return np.zeros_like(mask_0c_uint8), np.zeros_like(mask_0c_uint8)

    thresh_20 = (1.0 - lir20) * max_r
    thresh_40 = (1.0 - lir40) * max_r

    mask_20c = ((dist_inside >= thresh_20).astype(np.uint8)) * 255
    mask_40c = ((dist_inside >= thresh_40).astype(np.uint8)) * 255
    return mask_20c, mask_40c

# --- 6. AUTO-TRAIN & INFERENCE PIPELINE ---
def valid_images(folder):
    exts = (".png", ".jpg", ".jpeg")
    return sorted([f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(exts)])

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("predictions", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IceballUNet2D().to(device)
    weights_path = "models/iceball_2d.pth"
    count_path = "models/train_count.txt"

    def_sys = os.environ.get("CRYO_SYSTEM", "A")
    def_cfg = os.environ.get("NEEDLE_CONFIG", "single")
    def_pwr = float(os.environ.get("POWER_PERCENT", "100"))
    def_cyc = int(os.environ.get("NUM_CYCLES", "2"))
    def_thaw = os.environ.get("THAW_TYPE", "passive")
    def_min = float(os.environ.get("FREEZE_MINUTES", "5"))

    train_imgs = valid_images("data/train/images")
    train_masks = valid_images("data/train/masks")

    # Check if training image count changed since last training run
    prev_count = 0
    if os.path.exists(count_path):
        with open(count_path, "r") as f:
            prev_count = int(f.read().strip() or "0")

    need_retrain = (
        len(train_imgs) > 0
        and len(train_imgs) == len(train_masks)
        and (not os.path.exists(weights_path) or len(train_imgs) != prev_count)
    )

    if need_retrain:
        print(f"Training 2D U-Net on {len(train_imgs)} CBCT slices (fast CPU mode)...")
        dataset = CBCTSliceDataset(train_imgs, train_masks, augment=True, repeats=8)
        loader = DataLoader(dataset, batch_size=min(4, len(dataset)), shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        model.train()
        for epoch in range(25):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = dice_bce_loss(model(x), y)
                loss.backward()
                optimizer.step()

        torch.save(model.state_dict(), weights_path)
        with open(count_path, "w") as f:
            f.write(str(len(train_imgs)))
        print("Training finished and weights saved.")
    elif os.path.exists(weights_path):
        print("No new training images detected -> loading saved model weights instantly.")
        model.load_state_dict(torch.load(weights_path, map_location=device))

    inbox_files = [f for f in valid_images("data/inbox") if not os.path.basename(f).startswith("done_")]
    if inbox_files and os.path.exists(weights_path):
        model.eval()
        for fpath in inbox_files:
            fname = os.path.basename(fpath)
            dos = compute_lir_and_ccd(fname, def_sys, def_cfg, def_pwr, def_cyc, def_thaw, def_min)

            orig = cv2.imread(fpath)
            gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
            cropped_gray, (y1, y2, x1, x2) = crop_white_borders(gray)
            ch, cw = cropped_gray.shape[:2]

            inp_2ch = prepare_2ch_input(cropped_gray, 256, sigma_px=dos["sigma_px"])
            gemini_att = gemini_locate_iceball_prior(cv2.resize(cropped_gray, (256, 256)))
            if gemini_att is not None:
                inp_2ch[1] = 0.5 * inp_2ch[1] + 0.5 * gemini_att

            inp_tensor = torch.tensor(inp_2ch, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(inp_tensor).squeeze().cpu().numpy()

            clean_256 = filter_best_iceball_region(pred, inp_2ch[1])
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

