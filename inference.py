#!/usr/bin/env python3
"""
inference.py – Model inference on anonymised chest X‑ray DICOMs.

This script loads the DenseNet‑121 model (TorchXRayVision), iterates over all
DICOM files in ANON_DIR, applies the preprocessing pipeline (from preprocess.py),
obtains pathology probabilities, and logs the results to Master_Results.csv.

The operating threshold is NOT applied here; the "ai_triage" column is filled
with "PENDING". Threshold calibration will be done later in statistics.py.

After successful inference, the DICOM file is moved to PROCESSED_DIR.
"""

import sys
import csv
import shutil
from datetime import datetime
from pathlib import Path
import torch
import torchxrayvision as xrv
import pydicom

# Import configuration and preprocessing utilities
from config import (
    DEVICE,
    ANON_DIR,
    RESULTS_DIR,
    PROCESSED_DIR,
    MASTER_CSV,
    ERROR_LOG,
    MODEL_WEIGHTS,
    PATHOLOGY_LABELS,
    STUDY_PATHOLOGIES,
)
from preprocess import load_and_preprocess

# ----------------------------------------------------------------------
# Model loading (once at module level, but we'll load inside main to allow
# for clean error handling and logging; however the model is a global
# variable that gets assigned once and reused for all cases)
# ----------------------------------------------------------------------
model = None

def load_model():
    """Load the DenseNet‑121 model with pretrained weights."""
    global model
    if model is None:
        print(f"Loading model '{MODEL_WEIGHTS}' on {DEVICE}...")
        model = xrv.models.DenseNet(weights=MODEL_WEIGHTS).to(DEVICE)
        model.eval()
        print("Model loaded and set to eval mode.")
    return model

# ----------------------------------------------------------------------
# Helper functions for inference
# ----------------------------------------------------------------------
def get_study_id_from_dicom(dcm_path: Path) -> str:
    """
    Read the PatientID tag from a DICOM file (the anonymised hash).
    This avoids reloading the pixel data for the ID only.
    """
    ds = pydicom.dcmread(dcm_path, stop_before_pixels=True)
    return ds.PatientID

def compute_study_scores(probs: torch.Tensor) -> dict:
    """
    Convert the model's 18‑class output probabilities into the 5 study‑specific scores.

    Args:
        probs: torch.Tensor of shape (1, 18) or (18,) – probabilities for each pathology.

    Returns:
        dict mapping output column names (without 'score_' prefix) to float.
    """
    # Ensure it's a 1D tensor of length 18
    if probs.dim() == 2:
        probs = probs.squeeze(0)
    probs_np = probs.cpu().numpy()
    
    # FIX: Guard against mismatched label dimensions
    assert len(probs_np) == len(PATHOLOGY_LABELS), (
        f"Model returned {len(probs_np)} labels but PATHOLOGY_LABELS "
        f"has {len(PATHOLOGY_LABELS)}. Check MODEL_WEIGHTS in config.py."
    )
    
    prob_dict = dict(zip(PATHOLOGY_LABELS, probs_np))

    # Compute any_abnormality as the maximum of all 18 scores
    any_abnormality = float(probs_np.max())

    # Compute the study‑specific scores using STUDY_PATHOLOGIES mapping
    result = {
        "any": any_abnormality,
        "lung_opacity": prob_dict.get("Lung Opacity", 0.0),
        "effusion": prob_dict.get("Effusion", 0.0),
        "cardiomegaly": prob_dict.get("Cardiomegaly", 0.0),
        "nodule": prob_dict.get("Nodule", 0.0),
    }
    return result

# ----------------------------------------------------------------------
# Main inference loop
# ----------------------------------------------------------------------
def main():
    # Ensure directories exist (config.py already created them, but safe)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Prepare CSV files (Master_Results and Error_Log)
    master_header = [
        "timestamp", "study_id", "score_any", "score_lung_opacity",
        "score_effusion", "score_cardiomegaly", "score_nodule",
        "ai_triage", "rad_finding", "rad_category"
    ]
    master_exists = MASTER_CSV.exists()
    master_fh = open(MASTER_CSV, "a", newline='')
    master_writer = csv.DictWriter(master_fh, fieldnames=master_header)
    if not master_exists:
        master_writer.writeheader()

    error_header = ["filename", "error_message", "timestamp"]
    error_exists = ERROR_LOG.exists()
    error_fh = open(ERROR_LOG, "a", newline='')
    error_writer = csv.DictWriter(error_fh, fieldnames=error_header)
    if not error_exists:
        error_writer.writeheader()

    # Load the model
    load_model()
    global model

    # Collect all DICOM files in ANON_DIR
    dicom_files = list(ANON_DIR.glob("*.dcm")) + list(ANON_DIR.glob("*.DCM"))
    total = len(dicom_files)
    if total == 0:
        print(f"No DICOM files found in {ANON_DIR.resolve()}. Exiting.")
        sys.exit(0)

    print(f"Found {total} DICOM files in {ANON_DIR.resolve()}")
    processed_count = 0
    error_count = 0
    all_any_scores = []  # to compute mean later

    for idx, dcm_path in enumerate(dicom_files, 1):
        print(f"[{idx}/{total}] Processing: {dcm_path.name} ... ", end="")
        try:
            # 1. Get anonymised study ID from the DICOM PatientID tag
            study_id = get_study_id_from_dicom(dcm_path)

            # 2. Preprocess the image (load, crop, normalise, etc.)
            img_tensor, _ = load_and_preprocess(dcm_path)

            # 3. Run inference (no gradient)
            with torch.no_grad():
                outputs = model(img_tensor)  # shape (1, 18)

            # Synchronise if using MPS (Apple Metal)
            if DEVICE.type == "mps":
                torch.mps.synchronize()

            # 4. Extract probabilities (sigmoid because model outputs logits)
            #    The DenseNet model returns logits; we apply sigmoid to get probabilities.
            probs = torch.sigmoid(outputs).squeeze(0)  # shape (18,)

            # 5. Compute study‑specific scores
            scores = compute_study_scores(probs)
            any_score = scores["any"]
            all_any_scores.append(any_score)

            # 6. Write row to Master_Results.csv (ai_triage = "PENDING")
            row = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "study_id": study_id,
                "score_any": f"{any_score:.4f}",
                "score_lung_opacity": f"{scores['lung_opacity']:.4f}",
                "score_effusion": f"{scores['effusion']:.4f}",
                "score_cardiomegaly": f"{scores['cardiomegaly']:.4f}",
                "score_nodule": f"{scores['nodule']:.4f}",
                "ai_triage": "PENDING",
                "rad_finding": "",
                "rad_category": "",
            }
            master_writer.writerow(row)
            master_fh.flush()  # ensure data is written immediately

            # 7. Move the processed DICOM to PROCESSED_DIR
            dest_path = PROCESSED_DIR / dcm_path.name
            shutil.move(str(dcm_path), str(dest_path))

            processed_count += 1
            print(f"✓ Processed | any_abnormality: {any_score:.4f}")

        except Exception as e:
            error_count += 1
            error_row = {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "filename": dcm_path.name,
                "error_message": str(e),
            }
            error_writer.writerow(error_row)
            error_fh.flush()
            print(f"✗ Error: {e}")

    # Close open file handles
    master_fh.close()
    error_fh.close()

    # Print final summary
    mean_any = sum(all_any_scores) / len(all_any_scores) if all_any_scores else 0.0
    print("\n" + "=" * 50)
    print("INFERENCE COMPLETE")
    print(f"  Total files:         {total}")
    print(f"  Successfully processed: {processed_count}")
    print(f"  Errors:                {error_count}")
    print(f"  Mean any_abnormality score: {mean_any:.4f}")
    print(f"  Results saved to:    {MASTER_CSV.resolve()}")
    print(f"  Error log:           {ERROR_LOG.resolve()}")
    print("=" * 50)

if __name__ == "__main__":
    main()
    sys.exit(0)