#!/usr/bin/env python3
"""
preprocess.py – Preprocessing pipeline for anonymised chest X‑ray DICOMs.

This module provides the load_and_preprocess() function, which is used by
inference.py and gradcam.py to convert a DICOM file into a tensor ready
for the DenseNet‑121 model (TorchXRayVision).

All configuration parameters (crop fraction, image size, device) are
imported from config.py.
"""

import sys
from pathlib import Path
import numpy as np
import torch
import pydicom
from pydicom.errors import InvalidDicomError
import torchxrayvision as xrv
import matplotlib.pyplot as plt

# Import all required configuration constants
from config import (
    THORACIC_CROP,
    IMAGE_SIZE,
    DEVICE,
    ANON_DIR,
    FIGURES_DIR,
)

# ----------------------------------------------------------------------
# Main preprocessing function
# ----------------------------------------------------------------------
def load_and_preprocess(dcm_path: Path) -> tuple[torch.Tensor, np.ndarray]:
    """
    Load an anonymised DICOM and apply the standardised preprocessing pipeline.

    Steps (in order):
        1. Load DICOM and extract pixel array as float.
        2. Thoracic crop: keep top THORACIC_CROP fraction of rows.
        3. Normalise to [0, 1] using min‑max scaling.
        4. Rescale to [0, 255] (multiply by 255).
        5. Apply xrv.datasets.normalize(img, 255) to map to [-1024, +1024].
        6. Apply XRayCenterCrop and XRayResizer to obtain 224×224.
        7. Convert to tensor, add batch & channel dimensions, move to DEVICE.

    Args:
        dcm_path: Path to a DICOM file (already anonymised).

    Returns:
        img_tensor: torch.Tensor of shape (1, 1, 224, 224), float32, on DEVICE.
        img_224:    np.ndarray of shape (224, 224), float32 – the preprocessed
                    image before adding batch/channel dimensions (useful for
                    visualisation and GradCAM).

    Raises:
        ValueError: if the image has invalid dimensions, is blank, has wrong
                    aspect ratio, or any other preprocessing failure.
    """
    # 1. Load DICOM and extract pixel array
    try:
        ds = pydicom.dcmread(dcm_path, force=False)
        img = ds.pixel_array.astype(np.float32)
    except (InvalidDicomError, AttributeError, OSError) as e:
        raise ValueError(f"Failed to read DICOM {dcm_path.name}: {e}") from e

    # 2. Ensure 2D grayscale (if 3D, take the first channel or first frame)
    if img.ndim == 3:
        # Distinguish colour DICOMs (H, W, C) from multi-frame (frames, H, W)
        if img.shape[2] <= 4:
            img = img[:, :, 0]       # colour DICOM: (H, W, C) → take first channel
        else:
            img = img[0, :, :]       # multi-frame DICOM: (frames, H, W) → take first frame
    elif img.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {img.shape}")

    # 3. Validate image is not blank (standard deviation > 1.0)
    if img.std() <= 1.0:
        raise ValueError(f"Image appears blank (std={img.std():.2f})")

    # 4. Validate frontal view by aspect ratio (height/width)
    h, w = img.shape
    aspect = h / w
    if not (0.7 <= aspect <= 1.4):
        raise ValueError(f"Aspect ratio {aspect:.2f} not in [0.7,1.4] – not a typical frontal CXR")

    # 5. Thoracic crop: keep top THORACIC_CROP fraction of rows
    crop_height = int(h * THORACIC_CROP)
    if crop_height < 1:
        crop_height = 1
    img = img[0:crop_height, :]

    # 6. Normalise to [0, 1] (min‑max scaling with small epsilon)
    img_min = img.min()
    img_max = img.max()
    if img_max - img_min < 1e-6:
        raise ValueError("Image has zero dynamic range")
    img = (img - img_min) / (img_max - img_min + 1e-10)

    # 7. Scale to [0, 255] (standard range for xrv.datasets.normalize)
    img = img * 255.0

    # 8. Apply xrv.datasets.normalize to map [0,255] → [-1024, +1024]
    #    This function performs: (img - maxval/2) / (maxval/2) * 1024
    #    where maxval = 255. Equivalent to: (img - 127.5) / 127.5 * 1024
    img = xrv.datasets.normalize(img, maxval=255)

    # 9. Apply XRayCenterCrop (crops central square, keeps largest possible square)
    #    and XRayResizer (resizes to IMAGE_SIZE × IMAGE_SIZE)
    # FIX: The transforms expect input shape (1, H, W) – add a channel dimension.
    center_crop = xrv.datasets.XRayCenterCrop()
    resizer = xrv.datasets.XRayResizer(IMAGE_SIZE)
    img = center_crop(img[None, ...])[0]   # add channel dim, remove after
    img = resizer(img[None, ...])[0]       # add channel dim, remove after

    # 10. Convert to torch tensor: shape (224, 224) → (1, 1, 224, 224)
    img_tensor = torch.from_numpy(img).float()
    img_tensor = img_tensor.unsqueeze(0)   # add channel dim → (1, 224, 224)
    img_tensor = img_tensor.unsqueeze(0)   # add batch dim   → (1, 1, 224, 224)

    img_tensor = img_tensor.to(DEVICE)

    # Also return the 2D array (before adding batch/channel) for visualisation
    img_224 = img.astype(np.float32)

    return img_tensor, img_224


# ----------------------------------------------------------------------
# Test / demo block
# ----------------------------------------------------------------------
def main():
    """Test load_and_preprocess on the first DICOM found in ANON_DIR."""
    # Ensure the figures directory exists
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Find all DICOM files in ANON_DIR
    dicom_files = list(ANON_DIR.glob("*.dcm")) + list(ANON_DIR.glob("*.DCM"))
    if not dicom_files:
        print(f"❌ No DICOM files found in {ANON_DIR.resolve()}")
        print("   Please run anonymise.py first to create anonymised copies.")
        sys.exit(1)

    # Take the first file
    test_dcm = dicom_files[0]
    print(f"Testing load_and_preprocess on: {test_dcm.name}")

    try:
        img_tensor, img_224 = load_and_preprocess(test_dcm)

        # Print tensor information
        print("\n✅ Preprocessing successful")
        print(f"   Tensor shape      : {img_tensor.shape}")
        print(f"   Tensor dtype      : {img_tensor.dtype}")
        print(f"   Tensor device     : {img_tensor.device}")
        print(f"   Tensor min/max    : {img_tensor.min().item():.3f} / {img_tensor.max().item():.3f}")
        print(f"   Image 224 shape   : {img_224.shape}")
        print(f"   Image 224 min/max : {img_224.min():.3f} / {img_224.max():.3f}")

        # Save the preprocessed image for visual inspection
        output_path = FIGURES_DIR / "preprocess_test.png"
        plt.figure(figsize=(6, 6))
        plt.imshow(img_224, cmap='gray')
        plt.title(f"Preprocessed (224×224) – {test_dcm.name}")
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        print(f"\n📸 Preprocessed image saved to: {output_path.resolve()}")
        plt.close()

    except Exception as e:
        print(f"\n❌ Preprocessing failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
    sys.exit(0)