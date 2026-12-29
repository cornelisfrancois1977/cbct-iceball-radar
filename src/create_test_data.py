import os
import cv2
import numpy as np

os.makedirs("data/train/images", exist_ok=True)
os.makedirs("data/train/masks", exist_ok=True)
os.makedirs("data/inbox", exist_ok=True)

def make_synthetic_cbct(seed=42):
    rng = np.random.default_rng(seed)
    size = 256
    # 1. Soft tissue background (~130 intensity) with CBCT scatter/streak noise
    img = np.full((size, size), 135, dtype=np.float32)
    noise = rng.normal(0, 14, (size, size))
    img += noise

    # 2. Hypoattenuating Iceball (~65 intensity, elliptical ablation zone)
    mask = np.zeros((size, size), dtype=np.uint8)
    center = (128 + int(rng.integers(-15, 15)), 128 + int(rng.integers(-15, 15)))
    axes = (42, 34)
    cv2.ellipse(mask, center, axes, 15, 0, 360, 255, -1)

    # Apply smooth margin gradient to simulate partial-volume freezing edge
    blurred_mask = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (9, 9), 2.0)
    img = img * (1 - blurred_mask) + 65.0 * blurred_mask

    # 3. Hyperdense Cryoprobe Tip (~245 intensity) + slight beam-hardening streak
    cv2.line(img, (center[0] - 80, center[1] - 40), center, 250, 3)

    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, mask

# Create 2 training pairs
for i in (1, 2):
    train_img, train_mask = make_synthetic_cbct(seed=10 + i)
    cv2.imwrite(f"data/train/images/synth_case_{i}.png", train_img)
    cv2.imwrite(f"data/train/masks/synth_case_{i}.png", train_mask)

# Create 1 unlabeled test image for the inbox
test_img, _ = make_synthetic_cbct(seed=99)
cv2.imwrite("data/inbox/test_cbct_01.png", test_img)
print("Generated synth_case_1.png, synth_case_2.png, and test_cbct_01.png!")
