#!/usr/bin/env python3
"""
gradcam.py – Generate Grad‑CAM heatmaps for all processed cases and prepare
the radiologist survey subset.

This script assumes:
    - inference.py has already been run (Master_Results.csv exists).
    - statistics.py has been run (ai_triage column filled with 'REFER'/'NORMAL').
    - All DICOM files have been moved to PROCESSED_DIR by inference.py.
    - The fix for preprocess.py (XRayCenterCrop expects (1,H,W)) has been applied.
"""

import sys
import shutil
from pathlib import Path
import numpy as np
import torch
import torchxrayvision as xrv
import cv2
import matplotlib.pyplot as plt
import pandas as pd
import csv

# Import configuration and preprocessing
from config import (
    DEVICE,
    PROCESSED_DIR,
    RESULTS_DIR,
    GRADCAM_DIR,
    SURVEY_DIR,
    MASTER_CSV,
    ERROR_LOG,
    MODEL_WEIGHTS,
    IMAGE_SIZE,
    PATHOLOGY_LABELS,
    SURVEY_REFER_N,
    SURVEY_NORMAL_N,
    SURVEY_SEED,
)
from preprocess import load_and_preprocess

# ----------------------------------------------------------------------
# Global model variable (loaded once)
# ----------------------------------------------------------------------
model = None

def load_model():
    """Load the DenseNet‑121 model with the same weights used in inference."""
    global model
    if model is None:
        print(f"Loading model '{MODEL_WEIGHTS}' on {DEVICE}...")
        model = xrv.models.DenseNet(weights=MODEL_WEIGHTS).to(DEVICE)
        model.eval()
        print("Model loaded and set to eval mode.")
    return model

# ----------------------------------------------------------------------
# Hook‑based Grad‑CAM (no autograd.clone() – uses register_hook)
# ----------------------------------------------------------------------
def generate_gradcam(img_tensor: torch.Tensor, target_idx: int) -> np.ndarray:
    """
    Generate a Grad‑CAM heatmap using forward/backward hooks on model.features.

    Args:
        img_tensor: (1, 1, 224, 224) tensor on DEVICE.
        target_idx: Index of the target pathology in PATHOLOGY_LABELS.

    Returns:
        heatmap: (224, 224) float32 array normalised to [0, 1].
    """
    global model
    if model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")

    # Storage for activations and gradients
    activations = []
    gradients = []

    def save_activation(module, input, output):
        """Forward hook: store the output feature map."""
        activations.append(output)

    def save_gradient(grad):
        """Backward hook: store the gradient of the score w.r.t. the activation."""
        gradients.append(grad.detach())

    # ---- Forward pass with hook on model.features ----
    handle_fwd = model.features.register_forward_hook(save_activation)

    # Enable gradients for the input tensor (required for backward)
    img_tensor = img_tensor.requires_grad_(True)
    model.zero_grad()

    # Forward pass
    output = model(img_tensor)               # shape (1, 18) – logits
    handle_fwd.remove()                      # Remove forward hook

    # ---- Register backward hook on the captured activation tensor ----
    acts = activations[0]                    # shape (1, C, H, W)
    acts.retain_grad()
    handle_bwd = acts.register_hook(save_gradient)

    # ---- Backward pass ----
    # Compute score for the target class (logit, but we apply sigmoid for consistency)
    # The model outputs logits; the score for backward can be the logit or the
    # probability. Using the logit works fine – we just need a scalar.
    score = output[0, target_idx]
    score.backward(retain_graph=False)

    handle_bwd.remove()

    # ---- Extract gradients and activations ----
    # Both have shape (1, C, H, W). Remove batch dimension.
    grads = gradients[0].cpu().numpy()[0]    # (C, H, W)
    acts  = activations[0].detach().cpu().numpy()[0]  # (C, H, W)

    # ---- Compute Grad‑CAM ----
    # Global average pooling of gradients over spatial dimensions
    weights = np.mean(grads, axis=(1, 2))    # (C,)
    # Weighted combination of activation maps
    cam = np.sum(weights[:, None, None] * acts, axis=0)  # (H, W)
    # ReLU (only positive contributions)
    cam = np.maximum(cam, 0)
    # Normalise to [0, 1]
    if cam.max() - cam.min() > 1e-8:
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-10)
    else:
        cam = np.zeros_like(cam)

    # Resize to the model input size (224×224)
    cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
    return cam.astype(np.float32)


# ----------------------------------------------------------------------
# Save a figure with original image and heatmap overlay
# ----------------------------------------------------------------------
def save_heatmap_figure(study_id: str, img_224: np.ndarray, heatmap: np.ndarray,
                        score_any: float, triage: str):
    """
    Create a two‑panel figure: left = original CXR, right = overlay with heatmap.
    Saved to GRADCAM_DIR / f"{study_id}.png".
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

    # Panel 1: original image (grayscale)
    ax1.imshow(img_224, cmap='gray')
    ax1.set_title("Original", fontsize=12)
    ax1.axis('off')

    # Panel 2: original + heatmap overlay (jet, alpha=0.4)
    ax2.imshow(img_224, cmap='gray')
    # Overlay heatmap with a colormap
    hm_overlay = ax2.imshow(heatmap, cmap='jet', alpha=0.4, vmin=0, vmax=1)
    ax2.set_title(f"Grad‑CAM | Score: {score_any:.3f} | {triage}", fontsize=12)
    ax2.axis('off')

    # Super title with study ID
    fig.suptitle(f"Study ID: {study_id}", fontsize=14, y=0.98)

    plt.tight_layout()
    output_path = GRADCAM_DIR / f"{study_id}.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    return output_path


# ----------------------------------------------------------------------
# Prepare radiologist survey subset (after all heatmaps exist)
# ----------------------------------------------------------------------
def prepare_survey():
    """
    Randomly sample SURVEY_REFER_N REFER and SURVEY_NORMAL_N NORMAL cases
    from Master_Results.csv (must have ai_triage already assigned).
    Copy the corresponding heatmap PNGs to SURVEY_DIR and write a CSV
    with blank columns for radiologist coherence scores.
    """
    print("\nPreparing radiologist survey...")
    if not MASTER_CSV.exists():
        print(f"ERROR: {MASTER_CSV} not found. Run inference.py first.")
        return

    df = pd.read_csv(MASTER_CSV)

    # Ensure ai_triage column exists (should be filled by statistics.py)
    if 'ai_triage' not in df.columns:
        print("ERROR: 'ai_triage' column missing in Master_Results.csv. "
              "Run statistics.py to calibrate thresholds first.")
        return

    # Keep only cases where the heatmap file actually exists
    df['heatmap_path'] = df['study_id'].apply(lambda sid: GRADCAM_DIR / f"{sid}.png")
    df = df[df['heatmap_path'].apply(lambda p: p.exists())]

    # Separate triage categories, skip any 'PENDING'
    refer_df = df[df['ai_triage'] == 'REFER']
    normal_df = df[df['ai_triage'] == 'NORMAL']

    if len(refer_df) == 0 or len(normal_df) == 0:
        print(f"WARNING: Not enough triaged cases. REFER: {len(refer_df)}, NORMAL: {len(normal_df)}")
        # Proceed with what we have
        n_refer = min(SURVEY_REFER_N, len(refer_df))
        n_normal = min(SURVEY_NORMAL_N, len(normal_df))
    else:
        n_refer = SURVEY_REFER_N
        n_normal = SURVEY_NORMAL_N

    # Sample with fixed random seed for reproducibility
    sampled_refer = refer_df.sample(n=n_refer, random_state=SURVEY_SEED) if n_refer > 0 else pd.DataFrame()
    sampled_normal = normal_df.sample(n=n_normal, random_state=SURVEY_SEED) if n_normal > 0 else pd.DataFrame()

    survey_df = pd.concat([sampled_refer, sampled_normal], ignore_index=True)

    # Create SURVEY_DIR if needed
    SURVEY_DIR.mkdir(parents=True, exist_ok=True)

    # Copy heatmap PNGs and build output rows
    survey_rows = []
    for _, row in survey_df.iterrows():
        src = Path(row['heatmap_path'])
        dst = SURVEY_DIR / src.name
        shutil.copy2(str(src), str(dst))
        survey_rows.append({
            'study_id': row['study_id'],
            'ai_triage': row['ai_triage'],
            'score_any': row['score_any'],
            'gradcam_path': str(dst),
            'coherence_score_rad1': '',
            'coherence_score_rad2': ''
        })

    # Save the survey case list
    survey_out_df = pd.DataFrame(survey_rows)
    survey_out_csv = RESULTS_DIR / 'survey_cases.csv'
    survey_out_df.to_csv(survey_out_csv, index=False)

    print(f"Survey ready: {len(survey_rows)} cases")
    print(f"  REFER:  {n_refer} cases")
    print(f"  NORMAL: {n_normal} cases")
    print(f"  Heatmaps copied to: {SURVEY_DIR.resolve()}")
    print(f"  Case list: {survey_out_csv.resolve()}")


# ----------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------
def main():
    # Ensure output directories exist
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    SURVEY_DIR.mkdir(parents=True, exist_ok=True)

    # Load model
    load_model()

    # Read Master_Results.csv
    if not MASTER_CSV.exists():
        print(f"ERROR: {MASTER_CSV} not found. Run inference.py first.")
        sys.exit(1)

    master_df = pd.read_csv(MASTER_CSV)
    # Convert score columns to float (they may be stored as strings)
    for col in ['score_any', 'score_lung_opacity']:
        if col in master_df.columns:
            master_df[col] = pd.to_numeric(master_df[col], errors='coerce')

    # Prepare error log (append mode)
    error_fh = open(ERROR_LOG, "a", newline='')
    error_writer = csv.DictWriter(error_fh, fieldnames=["filename", "error_message", "timestamp"])
    # No need to write header again (assume exists from inference.py)

    total = len(master_df)
    success = 0
    errors = 0

    print(f"Generating Grad‑CAM heatmaps for {total} cases...")

    for idx, row in master_df.iterrows():
        study_id = row['study_id']
        print(f"[{idx+1}/{total}] Processing study {study_id} ... ", end="")

        try:
            # Find DICOM file in PROCESSED_DIR (must have been moved by inference.py)
            dcm_path = PROCESSED_DIR / f"{study_id}.dcm"
            if not dcm_path.exists():
                # Fallback: maybe DCM extension uppercase? or file named differently?
                alt_path = PROCESSED_DIR / f"{study_id}.DCM"
                if alt_path.exists():
                    dcm_path = alt_path
                else:
                    raise FileNotFoundError(f"DICOM {study_id}.dcm not found in {PROCESSED_DIR}")

            # Load and preprocess image
            img_tensor, img_224 = load_and_preprocess(dcm_path)

            # Get the model's full output to decide target class
            with torch.no_grad():
                outputs = model(img_tensor)          # logits
                probs = torch.sigmoid(outputs).squeeze(0)  # (18,)

            # Determine target pathology index
            lung_opacity_idx = PATHOLOGY_LABELS.index("Lung Opacity")
            lung_score = probs[lung_opacity_idx].item()
            if lung_score < 0.1:
                target_idx = torch.argmax(probs).item()
                print(f"(fallback to {PATHOLOGY_LABELS[target_idx]}) ", end="")
            else:
                target_idx = lung_opacity_idx

            # Generate Grad‑CAM heatmap
            heatmap = generate_gradcam(img_tensor, target_idx)

            # Get score and triage from master CSV (score_any and ai_triage)
            score_any = row.get('score_any', 0.0)
            ai_triage = row.get('ai_triage', 'PENDING')
            if pd.isna(ai_triage) or ai_triage == 'PENDING':
                # Use a simple default threshold for display (0.5)
                triage = 'REFER' if score_any >= 0.5 else 'NORMAL'
                print(f"(triage pending -> using {triage}) ", end="")
            else:
                triage = ai_triage

            # Save figure
            save_heatmap_figure(study_id, img_224, heatmap, score_any, triage)

            # Force MPS synchronisation if needed (after backward calls inside generate_gradcam)
            if DEVICE.type == "mps":
                torch.mps.synchronize()

            success += 1
            print("✓ Heatmap saved")

        except Exception as e:
            errors += 1
            error_row = {
                "filename": f"study_{study_id}",
                "error_message": str(e),
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
            }
            error_writer.writerow(error_row)
            error_fh.flush()
            print(f"✗ Error: {e}")

    error_fh.close()

    print("\n" + "=" * 50)
    print("GRADCAM GENERATION COMPLETE")
    print(f"  Total cases:       {total}")
    print(f"  Successful heatmaps: {success}")
    print(f"  Errors:              {errors}")
    print(f"  Heatmaps stored in: {GRADCAM_DIR.resolve()}")
    print("=" * 50)

    # Prepare survey subset (only if we have heatmaps)
    if success > 0:
        prepare_survey()
    else:
        print("No heatmaps generated – survey preparation skipped.")


if __name__ == "__main__":
    main()
    sys.exit(0)