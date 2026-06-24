#!/usr/bin/env python3
"""
anonymise.py – DICOM de‑identification for the PAHS CXR‑AI validation study.

This script removes all Protected Health Information (PHI) from DICOM files
stored in DATA_DIR and saves anonymised copies to ANON_DIR. A key file mapping
the anonymised Study ID to the original accession number is written to
RESULTS_DIR/key_file.csv – this file must NEVER leave the offline workstation.

Usage:
    python anonymise.py

Dependencies:
    pydicom, hashlib, pathlib (all standard, except pydicom)
"""

import sys
import hashlib
import csv
from datetime import datetime
from pathlib import Path
import pydicom
from pydicom.errors import InvalidDicomError

# Import all configuration settings (paths, device, etc.)
from config import (
    DATA_DIR,
    ANON_DIR,
    RESULTS_DIR,
    KEY_FILE,          # SHA-256 mapping — NEVER SHARE
    ERROR_LOG,
    DEVICE,             # not used directly here but available if needed later
)

# ----------------------------------------------------------------------
# 1. DICOM TAGS TO REMOVE (complete PHI list from the study protocol)
# ----------------------------------------------------------------------
# These are standard DICOM keywords. pydicom allows deletion by attribute name.
PHI_TAGS = [
    "PatientName",
    "PatientID",                # Will be replaced by the hash, so we delete original
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "PatientTelephoneNumbers",
    "AccessionNumber",
    "ReferringPhysicianName",
    "InstitutionName",
    "InstitutionAddress",
    "StudyDescription",
    "RequestingPhysician",
    "PerformingPhysicianName",
    "OperatorsName",
    "StudyID",
]

# ----------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ----------------------------------------------------------------------
def generate_study_id_hash(patient_id: str, study_uid: str, sop_uid: str) -> str:
    """
    Generate a compact SHA‑256 hash from PatientID, StudyInstanceUID, and
    SOPInstanceUID.

    SOPInstanceUID is ALWAYS included, regardless of whether PatientID is
    present. StudyInstanceUID alone identifies one exam/visit, but a single
    exam commonly contains multiple distinct images (e.g. two PA exposures,
    or PA+lateral) that share the same StudyInstanceUID. Hashing on
    StudyInstanceUID alone caused distinct images within the same study to
    collide on the same output filename and silently overwrite one another.
    SOPInstanceUID is unique per individual image by the DICOM standard, so
    including it eliminates that collision risk.

    Args:
        patient_id: Original PatientID (may be empty or missing)
        study_uid: StudyInstanceUID (always present in valid DICOMs)
        sop_uid: SOPInstanceUID (always present in valid DICOMs; unique per image)

    Returns:
        16‑character hex string (first 16 chars of the full SHA‑256 hash)
    """
    if not patient_id:
        raw_string = f"{study_uid}{sop_uid}"
    else:
        raw_string = f"{patient_id}{study_uid}{sop_uid}"

    full_hash = hashlib.sha256(raw_string.encode("utf-8")).hexdigest()
    return full_hash[:16]   # Compact, still collision‑resistant for this study

def remove_phi_tags(dataset):
    """Delete all PHI tags from the DICOM dataset in‑place."""
    for tag_name in PHI_TAGS:
        if hasattr(dataset, tag_name):
            delattr(dataset, tag_name)

def anonymise_one_dicom(dicom_path: Path, key_writer, error_writer) -> bool:
    """
    Process a single DICOM file: read, anonymise, save, and log to key file.
    
    Returns:
        True on success, False on failure (already logged).
    """
    try:
        # Read the DICOM file (pydicom will handle both little‑ and big‑endian)
        ds = pydicom.dcmread(dicom_path, force=False)
        
        # Verify pixel data exists (basic integrity check)
        if not hasattr(ds, 'PixelData'):
            raise ValueError("No pixel data found – file may be corrupted")
        
        # Extract identifiers BEFORE anonymisation (we need original AccessionNumber)
        original_accession = getattr(ds, "AccessionNumber", "unknown")
        study_uid = getattr(ds, "StudyInstanceUID", None)
        if study_uid is None:
            raise ValueError("Missing StudyInstanceUID – cannot generate hash")

        sop_uid = getattr(ds, "SOPInstanceUID", None)
        if sop_uid is None:
            raise ValueError("Missing SOPInstanceUID – cannot generate hash")

        # Original PatientID (may be absent)
        original_patient_id = getattr(ds, "PatientID", "")
        
        # Generate the compact hash that will become the new PatientID
        new_patient_id = generate_study_id_hash(original_patient_id, study_uid, sop_uid)
        
        # Skip if this file has already been anonymised (re-run safety guard)
        output_path = ANON_DIR / f"{new_patient_id}.dcm"
        if output_path.exists():
            return True
        
        # ---- Remove all PHI tags ----
        remove_phi_tags(ds)
        
        # ---- Set the new, safe PatientID ----
        ds.PatientID = new_patient_id
        
        # ---- Save anonymised DICOM to ANON_DIR ----
        ds.save_as(output_path, write_like_original=False)
        
        # ---- Append a row to the key file (maps hash -> original accession) ----
        key_writer.writerow({
            "StudyID_hash": new_patient_id,
            "original_AccessionNumber": original_accession,
            "timestamp": datetime.now().isoformat()
        })
        
        return True
        
    except (InvalidDicomError, AttributeError, ValueError, OSError) as e:
        # Log any error that occurs during processing
        error_writer.writerow({
            "filename": dicom_path.name,
            "error_message": str(e),
            "timestamp": datetime.now().isoformat()
        })
        return False

# ----------------------------------------------------------------------
# 3. MAIN BLOCK
# ----------------------------------------------------------------------
def main():
    """Process all .dcm files in DATA_DIR."""
    # Ensure all required directories exist (config.py already does, but double‑check)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANON_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Prepare error log CSV (append mode, create headers if new)
    error_file_exists = ERROR_LOG.exists()
    error_fh = open(ERROR_LOG, "a", newline='')
    error_writer = csv.DictWriter(error_fh, fieldnames=["filename", "error_message", "timestamp"])
    if not error_file_exists:
        error_writer.writeheader()
    
    # Prepare key file (maps anonymised ID to original accession)
    key_file_path = KEY_FILE
    key_file_exists = key_file_path.exists()
    key_fh = open(key_file_path, "a", newline='')
    key_writer = csv.DictWriter(key_fh, fieldnames=["StudyID_hash", "original_AccessionNumber", "timestamp"])
    if not key_file_exists:
        # Write warning comment BEFORE the CSV header (so CSV parsers ignore it)
        key_fh.write("# NEVER TRANSFER THIS FILE EXTERNALLY - Contains original AccessionNumbers\n")
        key_writer.writeheader()
    
    # Find all DICOM files (case‑insensitive: .dcm, .DCM)
    dicom_files = list(DATA_DIR.glob("*.dcm")) + list(DATA_DIR.glob("*.DCM"))
    total = len(dicom_files)
    success_count = 0
    error_count = 0
    
    print(f"Found {total} DICOM files in {DATA_DIR.resolve()}")
    print("Processing...")
    
    for idx, dcm_path in enumerate(dicom_files, 1):
        print(f"[{idx}/{total}] Processing: {dcm_path.name} ... ", end="")
        success = anonymise_one_dicom(dcm_path, key_writer, error_writer)
        if success:
            success_count += 1
            print("✓ Anonymised")
        else:
            error_count += 1
            print("✗ Error (check error log)")
    
    # Close file handles
    error_fh.close()
    key_fh.close()
    
    # Final summary
    print("\n" + "="*50)
    print("ANONYMISATION COMPLETE")
    print(f"  Total files processed:  {total}")
    print(f"  Successfully anonymised: {success_count}")
    print(f"  Errors:                  {error_count}")
    print(f"  Key file (NEVER SHARE):  {key_file_path.resolve()}")
    print(f"  Error log:               {ERROR_LOG.resolve()}")
    print("="*50)

if __name__ == "__main__":
    # Ensure the config module has created all directories before we start
    # (config.py's __main__ block does that, but we also call main which checks again)
    main()
    sys.exit(0)
