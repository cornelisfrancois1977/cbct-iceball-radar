import os
import glob
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# --- 1. 2D U-NET ARCHITECTURE ---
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
        self.d1 = DoubleConv(1, 32)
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

# --- 2. SMART PREPROCESSING & DATA AUGMENTATION ---
def get_ct_crop_box(gray_img):
    """Finds the bounding box of the CT frame if surrounded by white slide borders."""
    non_white = np.where(gray_img < 245)
    if len(non_white[0]) == 0 or len(non_white[1]) == 0:
        return 0, gray_img.shape[0], 0, gray_img.shape[1]
    y1, y2 = non_white[0].min(), non_white[0].max() + 1
    x1, x2 = non_white[1].min(), non_white[1].max() + 1
    return y1, y2, x1, x2

def format_mask(mask_gray):
    """Ensures target iceball is white (1.0) and background is black (0.0)."""
    # If more than 50% of the image is white, it's a black-on-white drawing -> invert it
    if np.mean(mask_gray > 127) > 0.5:
        binary = (mask_gray < 127).astype(np.float32)
    else:
        binary = (mask_gray > 127).astype(np.float32)
    return binary

class CBCTSliceDataset(Dataset):
    def __init__(self, img_paths, mask_paths, size=256, augment=True, repeats=15):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.size = size
        self.augment = augment
        # Repeat small datasets per epoch so augmentation creates diverse examples
        self.repeats = repeats if augment else 1

    def __len__(self):
        return len(self.img_paths) * self.repeats

    def __getitem__(self, idx):
        real_idx = idx % len(self.img_paths)
        img = cv2.imread(self.img_paths[real_idx], cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(self.mask_paths[real_idx], cv2.IMREAD_GRAYSCALE)

        # Crop out any white slide borders identically on image and mask
        y1, y2, x1, x2 = get_ct_crop_box(img)
        img = img[y1:y2, x1:x2]
        mask = mask[y1:y2, x1:x2]

        img = cv2.resize(img, (self.size, self.size)).astype(np.float32) / 255.0
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        mask = format_mask(mask)

        # Data augmentation for small training sets
        if self.augment:
            if random.random() > 0.5:
                img = np.fliplr(img).copy()
                mask = np.fliplr(mask).copy()
            if random.random() > 0.5:
                img = np.flipud(img).copy()
                mask = np.flipud(mask).copy()
            k = random.randint(0, 3)
            if k > 0:
                img = np.rot90(img, k).copy()
                mask = np.rot90(mask, k).copy()
            # Slight random brightness/contrast jitter for CBCT exposure variation
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-0.05, 0.05)
            img = np.clip(img * alpha + beta, 0.0, 1.0)

        return (
            torch.tensor(img, dtype=torch.float32).unsqueeze(0),
            torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
        )

# --- 3. LOSS FUNCTION (Mean of Dice + BCE) ---
def dice_bce_loss(pred, target):
    bce = nn.BCELoss()(pred, target)
    smooth = 1e-5
    intersection = (pred * target).sum()
    dice = 1 - (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    return 0.5 * (bce + dice)

# --- 4. AUTO-TRAIN & INFERENCE PIPELINE ---
def valid_images(folder):
    exts = (".png", ".jpg", ".jpeg")
    return sorted([f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(exts)])

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("predictions", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IceballUNet2D().to(device)
    weights_path = "models/iceball_2d.pth"

    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))

    # A. RETRAIN IF LABELED IMAGES EXIST
    train_imgs = valid_images("data/train/images")
    train_masks = valid_images("data/train/masks")

    if len(train_imgs) > 0 and len(train_imgs) == len(train_masks):
        print(f"Training 2D U-Net on {len(train_imgs)} CBCT slices (with augmentation)...")
        dataset = CBCTSliceDataset(train_imgs, train_masks, augment=True, repeats=15)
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
        print("Training finished and weights saved.")

    # B. PREDICT ICEBALL MARGINS FOR NEW INBOX IMAGES
    inbox_files = [f for f in valid_images("data/inbox") if not os.path.basename(f).startswith("done_")]
    if inbox_files and os.path.exists(weights_path):
        model.eval()
        for fpath in inbox_files:
            fname = os.path.basename(fpath)
            orig = cv2.imread(fpath)
            gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

            # Crop white borders if present, run inference, and map back to full image
            y1, y2, x1, x2 = get_ct_crop_box(gray)
            cropped_gray = gray[y1:y2, x1:x2]
            ch, cw = cropped_gray.shape[:2]

            inp = torch.tensor(
                cv2.resize(cropped_gray, (256, 256)) / 255.0, dtype=torch.float32
            ).unsqueeze(0).unsqueeze(0).to(device)

            with torch.no_grad():
                pred = model(inp).squeeze().cpu().numpy()

            pred_crop_mask = cv2.resize((pred > 0.5).astype(np.uint8) * 255, (cw, ch))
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
