"""
Configuration module for the CXR AI shadow‑validation pipeline at PAHS.

All paths, model parameters, study criteria, and pathology labels are defined here.
Other scripts (e.g., inference.py, statistics.py) import this module.

When executed directly (python config.py), this script ensures all required
directories exist and prints a summary of the configuration.
"""

import sys
from pathlib import Path
import torch

# ----------------------------------------------------------------------
# 1. COMPUTING DEVICE
# ----------------------------------------------------------------------
# Use Apple Metal Performance Shaders (MPS) if available (Mac with Apple Silicon),
# otherwise fall back to CPU. CUDA can be added by replacing 'mps' with 'cuda'.
DEVICE = torch.device("mps") if torch.backends.mps.is_available() \
         else torch.device("cpu")

# ----------------------------------------------------------------------
# 2. DIRECTORY PATHS (all use pathlib.Path for cross‑platform safety)
# ----------------------------------------------------------------------
# Base directories – these mirror the project structure shown above.
DATA_DIR      = Path("data")          # Raw DICOMs from PACS export
ANON_DIR      = Path("primary_828")    # De‑identified DICOMs after anonymisation
RESULTS_DIR   = Path("results")       # CSV files with predictions and metrics
FIGURES_DIR   = Path("figures")       # All visual outputs (ROC curves, heatmaps)
PROCESSED_DIR = Path("processed")     # DICOMs moved here after successful inference

# Specific file paths inside RESULTS_DIR
MASTER_CSV    = RESULTS_DIR / "Master_Results.csv"   # Every case + AI predictions
METRICS_CSV   = RESULTS_DIR / "final_metrics.csv"    # Sensitivity, specificity, etc.
ERROR_LOG     = RESULTS_DIR / "error_log.csv"        # Any processing errors
KEY_FILE      = RESULTS_DIR / "key_file.csv"         # SHA-256 mapping — NEVER SHARE

# Subdirectories inside FIGURES_DIR for organised output
GRADCAM_DIR   = FIGURES_DIR / "gradcam"              # All GradCAM heatmaps
SURVEY_DIR    = FIGURES_DIR / "survey"               # Heatmaps selected for radiologist review

# ----------------------------------------------------------------------
# 3. DENSENET‑121 MODEL PARAMETERS (TorchXRayVision)
# ----------------------------------------------------------------------
# Pretrained weights identifier from TorchXRayVision.
# "densenet121-res224-all" uses a DenseNet‑121 trained on 224×224 crops
# from multiple large CXR datasets (NIH, CheXpert, MIMIC‑CXR, etc.)
MODEL_WEIGHTS = "densenet121-res224-all"

# Input image size (matches the weights' expected resolution)
IMAGE_SIZE    = 224                 # 224 × 224 pixels

# Thoracic cropping factor passed to XRayCenterCrop.
# Performs a centre crop to 85% of image dimensions, keeping lung
# fields centred and removing peripheral edges.
THORACIC_CROP = 0.85                # centre-crop fraction

# ----------------------------------------------------------------------
# 4. STUDY STATISTICAL PARAMETERS (success criteria & sample size)
# ----------------------------------------------------------------------
# Primary endpoint: target sensitivity for detecting any abnormality.
# We aim for ≥95% sensitivity (ability to correctly flag abnormal X‑rays).
TARGET_SENSITIVITY = 0.95

# Estimated prevalence of any chest X‑ray abnormality in the target population
# (healthy individuals undergoing routine health assessment).
PREVALENCE = 0.05                   # 5% expected abnormal

# Total number of cases to enrol. This sample size gives sufficient power
# to assess sensitivity given the prevalence and target sensitivity.
TARGET_N = 828

# Number of bootstrap resamples for confidence interval estimation.
# 10,000 is standard for stable 95% confidence intervals.
BOOTSTRAP_N = 10000

# ----------------------------------------------------------------------
# 5. PATHOLOGY LABELS (TorchXRayVision output order)
# ----------------------------------------------------------------------
# This list matches the exact order of the 18 probabilities returned by
# the DenseNet‑121 model from TorchXRayVision.
PATHOLOGY_LABELS = [
    "Atelectasis", "Consolidation", "Infiltration", "Pneumothorax",
    "Edema", "Emphysema", "Fibrosis", "Effusion", "Pneumonia",
    "Pleural_Thickening", "Cardiomegaly", "Nodule", "Mass", "Hernia",
    "Lung Lesion", "Fracture", "Lung Opacity", "Enlarged Cardiomediastinum"
]

# ----------------------------------------------------------------------
# 6. PRIMARY PATHOLOGIES FOR THIS STUDY
# ----------------------------------------------------------------------
# Each study pathology is mapped to either:
#   - None (meaning it will be derived from other labels, e.g., any_abnormality)
#   - A string that exactly matches one of the PATHOLOGY_LABELS
#
# The key names (left side) are used in the final results CSV.
STUDY_PATHOLOGIES = {
    "any_abnormality": None,          # Computed as the maximum score across all
                                      # 18 labels (i.e., any abnormality present)
    "lung_opacity":    "Lung Opacity",
    "pleural_effusion": "Effusion",
    "cardiomegaly":    "Cardiomegaly",
    "nodule_mass":     "Nodule",
}

# ----------------------------------------------------------------------
# 7. GRADCAM SURVEY PARAMETERS (for radiologist evaluation)
# ----------------------------------------------------------------------
# Total number of GradCAM heatmaps selected for the survey.
SURVEY_N = 100

# Number of heatmaps from cases that the AI classified as "REFER" (abnormal).
SURVEY_REFER_N = 50

# Number of heatmaps from cases that the AI classified as "NORMAL".
SURVEY_NORMAL_N = 50

# Random seed to ensure reproducible sampling when selecting survey cases.
SURVEY_SEED = 42

# ----------------------------------------------------------------------
# 8. DIRECTORY CREATION UTILITY (executed only when running config.py directly)
# ----------------------------------------------------------------------
def create_directories():
    """Create all required directories if they do not already exist."""
    dirs = [
        DATA_DIR, ANON_DIR, RESULTS_DIR, FIGURES_DIR, PROCESSED_DIR,
        GRADCAM_DIR, SURVEY_DIR
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        print(f"✓ Verified / created: {d.resolve()}")

def print_config():
    """Print all configuration parameters in a human‑readable format."""
    print("=" * 60)
    print("CXR AI SHADOW VALIDATION PIPELINE – CONFIGURATION")
    print("=" * 60)
    print(f"DEVICE                 : {DEVICE}")
    print("\n--- Paths ---")
    print(f"DATA_DIR               : {DATA_DIR.resolve()}")
    print(f"ANON_DIR               : {ANON_DIR.resolve()}")
    print(f"RESULTS_DIR            : {RESULTS_DIR.resolve()}")
    print(f"FIGURES_DIR            : {FIGURES_DIR.resolve()}")
    print(f"PROCESSED_DIR          : {PROCESSED_DIR.resolve()}")
    print(f"MASTER_CSV             : {MASTER_CSV.resolve()}")
    print(f"METRICS_CSV            : {METRICS_CSV.resolve()}")
    print(f"ERROR_LOG              : {ERROR_LOG.resolve()}")
    print(f"KEY_FILE               : {KEY_FILE.resolve()}")
    print(f"GRADCAM_DIR            : {GRADCAM_DIR.resolve()}")
    print(f"SURVEY_DIR             : {SURVEY_DIR.resolve()}")
    print("\n--- Model ---")
    print(f"MODEL_WEIGHTS          : {MODEL_WEIGHTS}")
    print(f"IMAGE_SIZE             : {IMAGE_SIZE}")
    print(f"THORACIC_CROP          : {THORACIC_CROP}")
    print("\n--- Study parameters ---")
    print(f"TARGET_SENSITIVITY     : {TARGET_SENSITIVITY}")
    print(f"PREVALENCE             : {PREVALENCE}")
    print(f"TARGET_N               : {TARGET_N}")
    print(f"BOOTSTRAP_N            : {BOOTSTRAP_N}")
    print("\n--- Pathology labels (first 5 shown) ---")
    print(f"Total labels           : {len(PATHOLOGY_LABELS)}")
    print(f"First 5                : {PATHOLOGY_LABELS[:5]} ...")
    print("\n--- Study pathologies mapping ---")
    for study_name, model_label in STUDY_PATHOLOGIES.items():
        if model_label is None:
            print(f"  {study_name:20} -> computed (max of all scores)")
        else:
            print(f"  {study_name:20} -> {model_label}")
    print("\n--- GradCAM survey ---")
    print(f"SURVEY_N               : {SURVEY_N}")
    print(f"SURVEY_REFER_N         : {SURVEY_REFER_N}")
    print(f"SURVEY_NORMAL_N        : {SURVEY_NORMAL_N}")
    print(f"SURVEY_SEED            : {SURVEY_SEED}")
    print("=" * 60)

if __name__ == "__main__":
    # When this script is executed directly, create directories and print config.
    print("Creating project directories...")
    create_directories()
    print("\nConfiguration summary:")
    print_config()
    sys.exit(0)