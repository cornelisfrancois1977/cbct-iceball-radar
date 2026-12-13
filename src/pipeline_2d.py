import os
import glob
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# --- 1. 2D U-NET ARCHITECTURE (2 Canaux : Image CBCT + Carte de proximité sonde) ---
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

# --- 2. DÉTECTION DU TRAJET DE SONDE (TRÈS BLANC OU TRÈS NOIR) & PRÉTRAITEMENT ---
def crop_white_borders(gray_img):
    """Rogne les marges blanches externes si l'image provient d'une capture d'écran."""
    non_white = np.where(gray_img < 245)
    if len(non_white[0]) == 0 or len(non_white[1]) == 0:
        return gray_img, (0, gray_img.shape[0], 0, gray_img.shape[1])
    y1, y2 = non_white[0].min(), non_white[0].max() + 1
    x1, x2 = non_white[1].min(), non_white[1].max() + 1
    return gray_img[y1:y2, x1:x2], (y1, y2, x1, x2)

def compute_probe_attention_map(gray_256):
    """
    Repère le trajet de la sonde (très blanc > 235 si aiguille en place,
    ou très noir < 20 si trajet retiré) à l'intérieur du champ de vue central,
    et génère une carte de chaleur gaussienne centrée sur ce trajet.
    """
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
        att_map = np.exp(-(dist ** 2) / (2 * (45.0 ** 2)))
    else:
        dist_center = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
        att_map = np.exp(-(dist_center ** 2) / (2 * (75.0 ** 2)))

    return att_map.astype(np.float32)

def prepare_2ch_input(gray_crop, size=256):
    """Prépare le tenseur 2 canaux [CBCT rehaussé CLAHE, Carte de proximité sonde]."""
    resized_u8 = cv2.resize(gray_crop, (size, size))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(resized_u8).astype(np.float32) / 255.0
    probe_map = compute_probe_attention_map(resized_u8)
    stacked = np.stack([enhanced, probe_map], axis=0)
    return stacked

def format_mask(mask_gray):
    """Convertit un masque noir-sur-blanc ou blanc-sur-noir en cible blanche (1.0)."""
    if np.mean(mask_gray > 127) > 0.5:
        return (mask_gray < 127).astype(np.float32)
    return (mask_gray > 127).astype(np.float32)

# --- 3. DATASET & AUGMENTATION ANATOMIQUE ---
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
        inp_2ch = prepare_2ch_input(img, self.size)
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

# --- 4. LOSS FUNCTION (Mean of Dice + BCE) ---
def dice_bce_loss(pred, target):
    bce = nn.BCELoss()(pred, target)
    smooth = 1e-5
    intersection = (pred * target).sum()
    dice = 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return 0.5 * (bce + dice)

# --- 5. POST-TRAITEMENT : GARDER LA RÉGION LA PLUS PROCHE DE LA SONDE ---
def filter_best_iceball_region(prob_map, probe_att_map):
    """Élimine les faux positifs éloignés en gardant la composante la plus proche de la sonde."""
    bin_mask = (prob_map > 0.5).astype(np.uint8)
    bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask)

    if num_labels <= 1:
        return (bin_mask * 255).astype(np.uint8)

    best_label = 1
    best_score = -1.0
    for lbl in range(1, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area < 30:
            continue
        region_mask = (labels == lbl)
        score = float(np.sum(probe_att_map[region_mask] * prob_map[region_mask]))
        if score > best_score:
            best_score = score
            best_label = lbl

    clean_mask = ((labels == best_label).astype(np.uint8)) * 255
    return clean_mask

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

    train_imgs = valid_images("data/train/images")
    train_masks = valid_images("data/train/masks")

    if len(train_imgs) > 0 and len(train_imgs) == len(train_masks):
        print(f"Training 2D U-Net (Probe-Guided) on {len(train_imgs)} CBCT slices...")
        dataset = CBCTSliceDataset(train_imgs, train_masks, augment=True, repeats=25)
        loader = DataLoader(dataset, batch_size=min(4, len(dataset)), shuffle=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        model.train()
        for epoch in range(60):
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                loss = dice_bce_loss(model(x), y)
                loss.backward()
                optimizer.step()

        torch.save(model.state_dict(), weights_path)
        print("Training finished and weights saved.")
    elif os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))

    inbox_files = [f for f in valid_images("data/inbox") if not os.path.basename(f).startswith("done_")]
    if inbox_files and os.path.exists(weights_path):
        model.eval()
        for fpath in inbox_files:
            fname = os.path.basename(fpath)
            orig = cv2.imread(fpath)
            gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

            cropped_gray, (y1, y2, x1, x2) = crop_white_borders(gray)
            ch, cw = cropped_gray.shape[:2]

            inp_2ch = prepare_2ch_input(cropped_gray, 256)
            inp_tensor = torch.tensor(inp_2ch, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(inp_tensor).squeeze().cpu().numpy()

            clean_256 = filter_best_iceball_region(pred, inp_2ch[1])
            pred_crop_mask = cv2.resize(clean_256, (cw, ch), interpolation=cv2.INTER_NEAREST)
            full_mask = np.zeros(gray.shape[:2], dtype=np.uint8)
            full_mask[y1:y2, x1:x2] = pred_crop_mask

            contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            overlay = orig.copy()
            cv2.drawContours(overlay, contours, -1, (0, 0, 255), 2)

            cv2.imwrite(f"predictions/margin_{fname}", overlay)
            cv2.imwrite(f"predictions/mask_{fname}", full_mask)
            os.rename(fpath, os.path.join("data/inbox", f"done_{fname}"))
            print(f"Processed {fname} -> saved to predictions/")

if __name__ == "__main__":
    main()
