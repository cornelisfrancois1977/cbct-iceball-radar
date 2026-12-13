import os
import glob
import subprocess
import nibabel as nib
import numpy as np

def preprocess_cbct(in_path, out_path, hu_min=-150, hu_max=150):
    """Clips HU to enhance cryoablation iceball margin contrast and scales by 100."""
    img = nib.load(in_path)
    data = np.clip(img.get_fdata(), hu_min, hu_max) / 100.0
    nib.save(nib.Nifti1Image(data.astype(np.float32), img.affine, img.header), out_path)

def main():
    # 1. CHECK IF TRAINING DATA WAS UPDATED
    labeled_masks = glob.glob("data/labeled_cbct/*_mask.nii.gz")
    if labeled_masks:
        print(f"Found {len(labeled_masks)} labeled CBCT volumes. Preprocessing...")
        for scan in glob.glob("data/labeled_cbct/*_cbct.nii.gz"):
            prep_path = scan.replace("_cbct.nii.gz", "_prep.nii.gz")
            if not os.path.exists(prep_path):
                preprocess_cbct(scan, prep_path)

        print("Starting 3D U-Net fine-tuning via KCD framework...")
        # Replace 'train.py' with the exact entry script inside McGoughBill/KCD
        subprocess.run([
            "python", "KCD/train.py",
            "--data_dir", "data/labeled_cbct",
            "--save_dir", "models",
            "--epochs", "100",
            "--lr", "1e-4"
        ], check=True)

    # 2. CHECK FOR NEW SCANS IN INFERENCE INBOX
    inbox_scans = [f for f in glob.glob("data/inference_inbox/*.nii.gz") if not f.endswith("_done.nii.gz")]
    for scan in inbox_scans:
        base_name = os.path.basename(scan)
        print(f"Segmenting iceball margins for {base_name}...")
        prep_path = f"/tmp/{base_name}"
        out_mask = f"predictions/iceball_margin_{base_name}"
        
        preprocess_cbct(scan, prep_path)
        
        # Replace 'inference.py' with the exact inference script inside McGoughBill/KCD
        subprocess.run([
            "python", "KCD/inference.py",
            "--input", prep_path,
            "--output", out_mask,
            "--weights", "models/best_model.pth"
        ], check=True)
        
        # Mark scan as processed so it doesn't re-run on next push
        os.rename(scan, scan.replace(".nii.gz", "_done.nii.gz"))

if __name__ == "__main__":
    main()
