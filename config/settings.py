from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DATA_DIR = PROJECT_ROOT / "data" / "sample"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
INDEX_CACHE_DIR = PROJECT_ROOT / "models" / "rag_index"

SMALL_CSV_FILES = (
    "patients.csv",
    "allergies.csv",
    "careplans.csv",
    "devices.csv",
    "organizations.csv",
    "payers.csv",
    "providers.csv",
    "supplies.csv",
    "508 Version Version 44.1-New ICD-10-PCS.csv",
    "508 Version Version Version 44.1-New ICD-10-CM.csv",
)